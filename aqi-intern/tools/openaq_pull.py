#!/usr/bin/env python
"""Phase 7: bulk-download OpenAQ archive files for the selected stations.

Raw files are saved byte-for-byte; nothing is parsed here. Re-running is safe --
any file already on disk with nonzero size is skipped.

The archive is an AWS open-data bucket meant for bulk access, so this uses modest
concurrency rather than the 3 s serial spacing the plan mandates for the CPCB
portal. It still stops immediately on 403/429 or a run of failures.

Usage:
    python tools/openaq_pull.py --location 100 --years 2023 --limit 5   # dry run
    python tools/openaq_pull.py --stations stations.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from pathlib import Path

import requests
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from openaq_s3 import BUCKET_URL, fetch_key, list_prefix  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "openaq"
MANIFEST = RAW / "manifest.csv"
LOG = ROOT / "logs" / "openaq_download.log"

MANIFEST_FIELDS = [
    "location_id",
    "date",
    "key",
    "status",
    "bytes",
    "sha256",
    "timestamp",
]
GZIP_MAGIC = b"\x1f\x8b"
MAX_RETRIES = 2
BACKOFF_S = 10
CONSECUTIVE_FAILURE_LIMIT = 3

_local = threading.local()
_abort = threading.Event()
_abort_reason = ""
_lock = threading.Lock()
_consecutive_failures = 0


def session() -> requests.Session:
    s = getattr(_local, "s", None)
    if s is None:
        s = requests.Session()
        s.mount(BUCKET_URL, requests.adapters.HTTPAdapter(pool_maxsize=32))
        _local.s = s
    return s


def setup_logging() -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(LOG, encoding="utf-8")],
    )


def load_locations(args) -> list[int]:
    if args.location:
        return list(args.location)
    path = Path(args.stations)
    if not path.is_absolute():
        path = ROOT / path
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"{path} is empty -- run Phase 5 (select_stations.py) first")
    col = next((c for c in ("location_id", "station_id", "id") if c in rows[0]), None)
    if col is None:
        raise SystemExit(f"{path} has no location_id column (got {list(rows[0])})")
    return [int(r[col]) for r in rows if r[col]]


def date_from_key(key: str) -> str:
    stem = Path(key).name.replace(".csv.gz", "")
    d = stem.rsplit("-", 1)[-1]
    return f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 else d


def dest_for(location_id: int, key: str) -> Path:
    return RAW / str(location_id) / Path(key).name


def enumerate_targets(locations: list[int], start: date, end: date) -> list[tuple[int, str]]:
    """List the actual keys present, rather than guessing dates that may not exist."""
    targets: list[tuple[int, str]] = []
    for loc in tqdm(locations, desc="listing", unit="loc"):
        for year in range(start.year, end.year + 1):
            prefix = f"records/csv.gz/locationid={loc}/year={year}/"
            for key in list_prefix(prefix, delimiter=None, session=session()).keys:
                stamp = Path(key).name.replace(".csv.gz", "").rsplit("-", 1)[-1]
                if len(stamp) != 8:
                    continue
                d = date(int(stamp[:4]), int(stamp[4:6]), int(stamp[6:8]))
                if start <= d <= end:
                    targets.append((loc, key))
    return targets


def note_failure() -> None:
    global _consecutive_failures, _abort_reason
    with _lock:
        _consecutive_failures += 1
        if _consecutive_failures >= CONSECUTIVE_FAILURE_LIMIT:
            _abort_reason = f"{_consecutive_failures} consecutive failures"
            _abort.set()


def note_success() -> None:
    global _consecutive_failures
    with _lock:
        _consecutive_failures = 0


def download_one(location_id: int, key: str) -> dict:
    global _abort_reason
    dest = dest_for(location_id, key)
    row = {
        "location_id": location_id,
        "date": date_from_key(key),
        "key": key,
        "status": "",
        "bytes": 0,
        "sha256": "",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    if dest.exists() and dest.stat().st_size > 0:
        row["status"] = "skipped"
        row["bytes"] = dest.stat().st_size
        return row

    for attempt in range(MAX_RETRIES + 1):
        if _abort.is_set():
            row["status"] = "aborted"
            return row
        try:
            raw = fetch_key(key, session=session())
            if not raw or not raw.startswith(GZIP_MAGIC):
                raise ValueError(f"not gzip ({len(raw)} bytes)")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            row.update(
                status="downloaded",
                bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest(),
            )
            note_success()
            return row
        except requests.HTTPError as exc:
            code = exc.response.status_code if exc.response is not None else 0
            if code in (403, 429):
                with _lock:
                    _abort_reason = f"HTTP {code} on {key} -- backing off entirely"
                _abort.set()
                row["status"] = f"http_{code}"
                logging.error("%s %s", row["status"], key)
                return row
            if code == 404:
                row["status"] = "missing"
                logging.warning("404 %s", key)
                return row
            logging.warning("attempt %d failed for %s: %s", attempt + 1, key, exc)
        except Exception as exc:
            logging.warning("attempt %d failed for %s: %s", attempt + 1, key, exc)
        if attempt < MAX_RETRIES:
            time.sleep(BACKOFF_S)

    row["status"] = "failed"
    logging.error("gave up on %s", key)
    note_failure()
    return row


def append_manifest(rows: list[dict]) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    new = not MANIFEST.exists()
    with MANIFEST.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stations", default="stations.csv")
    ap.add_argument("--location", type=int, action="append", help="bypass stations.csv")
    ap.add_argument("--start", help="default: study_start from config.yaml")
    ap.add_argument("--end", help="default: study_end from config.yaml")
    ap.add_argument("--limit", type=int, help="stop after N files (dry run)")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    setup_logging()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    start = date.fromisoformat(args.start) if args.start else cfg["study_start"]
    end = date.fromisoformat(args.end) if args.end else cfg["study_end"]
    if isinstance(start, str):
        start, end = date.fromisoformat(start), date.fromisoformat(end)

    locations = load_locations(args)
    print(f"locations: {len(locations)}  window: {start}..{end}  workers: {args.workers}")

    targets = enumerate_targets(locations, start, end)
    if args.limit:
        targets = targets[: args.limit]
    print(f"files to consider: {len(targets)}")

    rows: list[dict] = []
    counts = {"downloaded": 0, "skipped": 0, "failed": 0, "missing": 0, "aborted": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_one, loc, key): key for loc, key in targets}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="downloading"):
            row = fut.result()
            rows.append(row)
            counts[row["status"]] = counts.get(row["status"], 0) + 1

    append_manifest(rows)

    print("\n--- summary ---")
    for k, v in counts.items():
        if v:
            print(f"{k:12s}: {v}")
    total_mb = sum(r["bytes"] for r in rows if r["status"] == "downloaded") / 1e6
    print(f"{'new bytes':12s}: {total_mb:.1f} MB")
    print(f"manifest    : {MANIFEST.relative_to(ROOT)}")
    if _abort.is_set():
        print(f"\nSTOPPED EARLY: {_abort_reason}")
        failures = [r["key"] for r in rows if r["status"] in ("failed", "aborted")]
        for f in failures[:10]:
            print(f"  {f}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
