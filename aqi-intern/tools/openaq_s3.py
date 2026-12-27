"""Shared helpers for the OpenAQ open-data archive on S3.

The bucket is public: no credentials, no API key. Layout is

    records/csv.gz/locationid=<id>/year=<YYYY>/month=<MM>/location-<id>-<YYYYMMDD>.csv.gz

one gzipped CSV per location per day, holding every parameter that location
reports. Cadence varies by network: Indian (CPCB/UPPCB) stations report every
15 minutes, so a full day is ~96 rows per parameter, not 24.
"""

from __future__ import annotations

import csv
import gzip
import io
import re
import time
from dataclasses import dataclass

import requests

BUCKET_URL = "https://openaq-data-archive.s3.amazonaws.com/"
MISSING_VALUE = -999.0
COLUMNS = [
    "location_id",
    "sensors_id",
    "location",
    "datetime",
    "lat",
    "lon",
    "parameter",
    "units",
    "value",
]


@dataclass
class Listing:
    prefixes: list[str]
    keys: list[str]


def _get(params: dict, session: requests.Session | None = None) -> str:
    """GET a listing, retrying transient network errors.

    S3 occasionally drops a connection mid-listing; without this a single timeout
    kills a whole inventory or download run.
    """
    http = session or requests
    last: Exception | None = None
    for attempt in range(4):
        try:
            r = http.get(BUCKET_URL, params=params, timeout=60)
            r.raise_for_status()
            return r.text
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status and status not in (429, 500, 502, 503, 504):
                raise
            last = exc
            time.sleep(2 * (attempt + 1))
    raise last  # type: ignore[misc]


def list_prefix(
    prefix: str, delimiter: str | None = "/", session: requests.Session | None = None
) -> Listing:
    """List one level of the bucket, following continuation tokens."""
    prefixes: list[str] = []
    keys: list[str] = []
    token = None
    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": 1000}
        if delimiter:
            params["delimiter"] = delimiter
        if token:
            params["continuation-token"] = token
        body = _get(params, session)
        prefixes += re.findall(
            r"<CommonPrefixes><Prefix>(.*?)</Prefix></CommonPrefixes>", body
        )
        keys += [k for k in re.findall(r"<Key>(.*?)</Key>", body) if not k.endswith("/")]
        m = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", body)
        if not m:
            return Listing(prefixes, keys)
        token = m.group(1)


def month_prefix(location_id: int, year: int, month: int) -> str:
    return f"records/csv.gz/locationid={location_id}/year={year}/month={month:02d}/"


def available_years(location_id: int, session: requests.Session | None = None) -> list[int]:
    listing = list_prefix(f"records/csv.gz/locationid={location_id}/", session=session)
    return sorted(int(m.group(1)) for p in listing.prefixes if (m := re.search(r"year=(\d{4})", p)))


def fetch_key(key: str, session: requests.Session | None = None) -> bytes:
    http = session or requests
    last: Exception | None = None
    for attempt in range(3):
        try:
            r = http.get(BUCKET_URL + key, timeout=120)
            r.raise_for_status()
            return r.content
        except (requests.Timeout, requests.ConnectionError) as exc:
            last = exc
            time.sleep(2 * (attempt + 1))
    raise last  # type: ignore[misc]


def decode_csv(raw: bytes) -> list[list[str]]:
    """Gunzip a record file and parse it into rows, header dropped.

    Indian files quote their fields and station names contain commas
    ("FTI Kidwai Nagar, Kanpur - UPPCB"), so splitting on "," shifts every column
    after the name. The cp1252 fallback is defensive; files seen so far are UTF-8.
    """
    data = gzip.decompress(raw)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("cp1252")
    rows = list(csv.reader(io.StringIO(text)))
    return [r for r in rows[1:] if r]
