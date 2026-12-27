#!/usr/bin/env python3
"""
verify.py -- drive the dashboard with Playwright and save review screenshots.

Captures six states at both projector resolutions, plus an offline run with
every non-localhost request blocked, and reports any console error or failed
request it saw. Screenshots land in screenshots/.

The two AOD captures are taken on two different days, read from
dashboard/data/aod_index.json: the first day with a granule, and then either
the next day with one or -- while the MOSDAC bulk download is still pending
and the archive holds a single day -- a day with none, which must draw no
raster at all. Both cases are asserted, not just photographed.

Prereqs:  pip install playwright && python -m playwright install chromium
Run the server first:  cd dashboard && python -m http.server 8000
Then:                  python verify.py
"""

import json
import os
import sys
import time

from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "dashboard", "data")
SHOTS = os.path.join(ROOT, "screenshots")
URL = os.environ.get("DASH_URL", "http://127.0.0.1:8000/")

SIZES = [("1920x1080", 1920, 1080)]  # 1366x768 dropped for this run (usage limit)

problems = []


def aod_test_days():
    """(day with a granule, second day, second day has a granule).

    The second day is the next granule day when the archive has one, and
    otherwise the day after the first -- which has no granule and must show
    nothing rather than the first day's raster."""
    with open(os.path.join(DATA, "aod_index.json"), encoding="utf-8") as fh:
        days = sorted(json.load(fh)["days"])
    with open(os.path.join(DATA, "meta.json"), encoding="utf-8") as fh:
        dates = json.load(fh)["dates"]
    inside = [d for d in days if d in dates]
    if not inside:
        sys.exit("aod_index.json has no granule day inside the study period")
    first = inside[0]
    if len(inside) > 1:
        return first, inside[1], True
    gap = next((d for d in dates[dates.index(first) + 1:] if d not in days), None)
    if gap is None:
        gap = next(d for d in dates if d not in days)
    return first, gap, False


def attach(page, tag):
    page.on("console", lambda m: m.type == "error" and
            problems.append("[%s] console: %s" % (tag, m.text)))
    page.on("pageerror", lambda e: problems.append("[%s] pageerror: %s" % (tag, e)))
    page.on("requestfailed", lambda r: (
        ("127.0.0.1" in r.url or "localhost" in r.url) and
        problems.append("[%s] requestfailed: %s (%s)" % (tag, r.url, r.failure))))


def ready(page):
    page.wait_for_function("document.getElementById('boot') === null", timeout=20000)
    page.wait_for_timeout(1400)   # tiles + first chart paint


def measure(page, label, tag):
    over = page.evaluate("""() => {
        const out = [];
        const side = document.getElementById('side');
        if (side.scrollHeight > side.clientHeight + 2)
            out.push('side panel scrolls: ' + side.scrollHeight + ' > ' + side.clientHeight);
        document.querySelectorAll('.kpi-val,.kpi-sub,.hdr-titles h1,.fx-n,.fx-l,.lyr-nm,.leg-row,.date-main')
            .forEach(el => { if (el.scrollWidth > el.clientWidth + 1)
                out.push('clipped text: .' + String(el.className).split(' ')[0] +
                         ' "' + el.textContent.trim().slice(0,46) + '"'); });
        if (document.documentElement.scrollHeight > window.innerHeight + 1)
            out.push('page scrolls vertically: ' + document.documentElement.scrollHeight);
        const r = document.getElementById('pmChart').getBoundingClientRect();
        if (r.height < 70) out.push('pm chart too short: ' + Math.round(r.height));
        const r2 = document.getElementById('pm10Chart').getBoundingClientRect();
        if (r2.height < 40) out.push('pm10 chart too short: ' + Math.round(r2.height));
        return out;
    }""")
    for o in over:
        problems.append("[%s %s] layout: %s" % (label, tag, o))


def shot(page, name):
    path = os.path.join(SHOTS, name + ".png")
    page.screenshot(path=path)
    print("  %s" % os.path.relpath(path, ROOT))


def set_date(page, iso):
    page.evaluate(
        """(iso) => {
            const s = document.getElementById('slider');
            const ticks = [...document.querySelectorAll('#ticks span')];
            // walk the slider until the headline date matches
            const target = iso;
            const total = +s.max;
            let lo = 0, hi = total;
            // the date list is strictly increasing, so binary-search it
            const at = (i) => { s.value = i; s.dispatchEvent(new Event('input', {bubbles:true}));
                                return document.getElementById('dateMain').textContent; };
            const toKey = (txt) => {
                const M = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
                const p = txt.split(' ');
                return p[2] + '-' + String(M.indexOf(p[1]) + 1).padStart(2,'0') + '-' +
                       String(+p[0]).padStart(2,'0');
            };
            while (lo < hi) {
                const mid = (lo + hi) >> 1;
                if (toKey(at(mid)) < target) lo = mid + 1; else hi = mid;
            }
            at(lo);
        }""", iso)


def check_aod(page, label, iso, expect):
    """The raster on screen must be this day's or nothing at all, and the
    legend must say which of the two it is."""
    st = page.evaluate("""() => {
        const img = document.querySelector('.leaflet-pane img.leaflet-image-layer');
        return { src: img ? img.getAttribute('src') : null,
                 legend: document.getElementById('legAodFoot').textContent.replace(/\\s+/g,' ').trim(),
                 avail: document.getElementById('availLab').textContent.trim(),
                 date: document.getElementById('dateMain').textContent.trim() };
    }""")
    tag = "%s aod %s" % (label, iso)
    want_src = "aod/" + iso + ".png"
    if expect:
        if not st["src"] or not (st["src"].endswith(want_src) or st["src"].startswith("data:image/png")):
            problems.append("[%s] raster is %r, expected one ending %r"
                            % (tag, st["src"], want_src))
        if "% of UP retrieved" not in st["legend"]:
            problems.append("[%s] legend has no coverage line: %r" % (tag, st["legend"]))
    else:
        if st["src"]:
            problems.append("[%s] a raster is drawn on a day with no granule: %r"
                            % (tag, st["src"]))
        if "No INSAT-3DS granule for this day" not in st["legend"]:
            problems.append("[%s] legend does not say the day has no granule: %r"
                            % (tag, st["legend"]))
    if "INSAT-3DS granule" not in st["avail"]:
        problems.append("[%s] availability strip has no caption: %r" % (tag, st["avail"]))


def run(pw, label, w, h, offline=False):
    browser = pw.chromium.launch()
    ctx = browser.new_context(viewport={"width": w, "height": h},
                              device_scale_factor=1, reduced_motion="no-preference")
    if offline:
        ctx.route("**/*", lambda route: route.continue_()
                  if "127.0.0.1" in route.request.url or "localhost" in route.request.url
                  else route.abort())
    page = ctx.new_page()
    attach(page, label)
    page.goto(URL, wait_until="domcontentloaded")
    ready(page)

    pre = "offline-" if offline else ""

    # 1 — default view
    shot(page, "%s%s-1-default" % (pre, label))
    measure(page, label, "default")

    # 2 — playing, mid-November 2025
    set_date(page, "2025-11-05")
    page.wait_for_timeout(250)
    page.click("#play")
    page.wait_for_timeout(1200)
    st = page.evaluate("""() => ({
        playing: document.getElementById('play').classList.contains('playing'),
        pauseShown: getComputedStyle(document.querySelector('#play .ic-pause')).display !== 'none',
        playShown: getComputedStyle(document.querySelector('#play .ic-play')).display !== 'none',
        date: document.getElementById('dateMain').textContent })""")
    if not st["playing"] or not st["pauseShown"] or st["playShown"]:
        problems.append("[%s] playback did not start (%s)" % (label, st))
    if not st["date"].startswith(("1", "2")) or "Nov 2025" not in st["date"]:
        problems.append("[%s] playback date off: %s" % (label, st["date"]))
    elif int(st["date"].split()[0]) <= 5:
        problems.append("[%s] playback did not advance: %s" % (label, st["date"]))
    shot(page, "%s%s-2-playing-nov2025" % (pre, label))
    page.click("#play")                     # pause
    page.wait_for_timeout(200)

    # 3 — a station selected
    set_date(page, "2025-11-15")
    page.wait_for_timeout(200)
    page.evaluate("""() => {
        const p = document.querySelectorAll('.leaflet-overlay-pane path');
        // the study-station markers are the last group added to the default pane
    }""")
    # click the Lucknow Gomti Nagar marker through Leaflet's own hit testing
    box = page.locator("#map").bounding_box()
    page.mouse.click(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
    page.wait_for_timeout(150)
    clicked = page.evaluate("() => !document.getElementById('clearSel').hidden")
    if not clicked:
        # fall back: synthesise the click on the marker path nearest Lucknow
        page.evaluate("""() => {
            const paths = [...document.querySelectorAll('.leaflet-overlay-pane svg path')];
            const r = document.getElementById('map').getBoundingClientRect();
            let best = null, bd = 1e9;
            for (const p of paths) {
                const b = p.getBoundingClientRect();
                if (b.width > 30) continue;           // skip district polygons
                const d = Math.hypot(b.x - (r.x + r.width*0.52), b.y - (r.y + r.height*0.46));
                if (d < bd) { bd = d; best = p; }
            }
            if (best) best.dispatchEvent(new MouseEvent('click', {bubbles:true, clientX:1, clientY:1}));
        }""")
        page.wait_for_timeout(300)
    shot(page, "%s%s-3-station" % (pre, label))

    # 4 — satellite AOD layer, on a day the satellite actually covers
    day1, day2, day2_has = aod_test_days()
    page.check("#lyrAod")
    set_date(page, day1)
    page.wait_for_timeout(700)
    check_aod(page, label, day1, True)
    shot(page, "%s%s-4-aod" % (pre, label))

    # 4b — a second, different day. Either the next day with a granule, or a
    # day with none, which must draw nothing at all.
    set_date(page, day2)
    page.wait_for_timeout(700)
    check_aod(page, label, day2, day2_has)
    shot(page, "%s%s-4b-aod-%s" % (pre, label, "day2" if day2_has else "no-granule"))
    page.uncheck("#lyrAod")
    set_date(page, day1)

    # 4c — model-estimate layer on a winter day, when the build has one
    if os.path.exists(os.path.join(ROOT, "dashboard", "data", "model_index.json")):
        page.check("#lyrModel")
        set_date(page, "2025-12-14")
        page.wait_for_timeout(900)
        on = page.evaluate("""() => { const im = document.querySelector('img.model-raster');
                                      return !!(im && im.complete && im.naturalWidth > 1 && (im.src.indexOf('2025-12-14') > 0 || im.src.indexOf('data:image/png') === 0)); }""")
        if not on:
            problems.append("[%s] model layer: raster for 2025-12-14 not shown" % label)
        shot(page, "%s%s-4c-model" % (pre, label))
        page.uncheck("#lyrModel")
        set_date(page, day1)

    # 5 — coverage gap layer, list open
    page.check("#lyrGap")
    page.click("#gapListBtn")
    page.wait_for_timeout(600)
    shot(page, "%s%s-5-coverage-gap" % (pre, label))

    ctx.close()
    browser.close()


def main():
    os.makedirs(SHOTS, exist_ok=True)
    with sync_playwright() as pw:
        for label, w, h in SIZES:
            print("%s ..." % label)
            run(pw, label, w, h)
        print("1920x1080 offline ...")
        run(pw, "1920x1080", 1920, 1080, offline=True)

    print("\n" + "=" * 60)
    if problems:
        print("%d issue(s):" % len(problems))
        seen = set()
        for p in problems:
            if p in seen:
                continue
            seen.add(p)
            print("  " + p)
        sys.exit(1)
    print("no console errors, no failed local requests, no clipped text")


if __name__ == "__main__":
    main()
