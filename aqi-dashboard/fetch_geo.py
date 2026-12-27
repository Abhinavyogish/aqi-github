#!/usr/bin/env python3
"""
fetch_geo.py -- one-off download of the boundary files build_data.py needs.

Source: geoBoundaries, gbOpen release, https://www.geoboundaries.org/
        Runfola et al. (2020), PLoS ONE. Licensed CC-BY 4.0.
        ADM1 = states/UTs of India, ADM2 = districts of India.

The files live behind Git LFS on GitHub, so they are pulled from the
media.githubusercontent.com endpoint rather than raw.githubusercontent.com
(which returns a 132-byte LFS pointer instead of the GeoJSON).

Run once, with network:  python fetch_geo.py
After that build_data.py and the dashboard are fully offline.
"""

import os
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
GEO = os.path.join(ROOT, "geo")
BASE = ("https://media.githubusercontent.com/media/wmgeolab/geoBoundaries/"
        "main/releaseData/gbOpen/IND/{lvl}/geoBoundaries-IND-{lvl}_simplified.geojson")

os.makedirs(GEO, exist_ok=True)
for lvl in ("ADM1", "ADM2"):
    dest = os.path.join(GEO, "geoBoundaries-IND-%s_simplified.geojson" % lvl)
    url = BASE.format(lvl=lvl)
    print("downloading %s -> %s" % (url, dest))
    urllib.request.urlretrieve(url, dest)
    size = os.path.getsize(dest)
    if size < 100_000:
        raise SystemExit("%s is only %d bytes -- probably a Git LFS pointer, "
                         "not the GeoJSON." % (dest, size))
    print("  %.1f MB" % (size / 1e6))
print("done")
