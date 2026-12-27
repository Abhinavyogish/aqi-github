/* ===========================================================================
   AI-Based Air Quality Estimation — Uttar Pradesh — review dashboard

   Everything drawn here comes out of dashboard/data/, which build_data.py
   writes from input/. The only numbers computed in the browser are plain
   aggregates (count, mean, min, max) over stations that actually reported on
   a given day. The browser estimates nothing itself. The optional "Model
   estimates" layer shows PG-KAN-GP grid predictions pre-computed by the
   modelling pipeline (data/model/, data/model_index.json); it is off by
   default and enabled only when those files exist.
   =========================================================================== */

(function () {
  'use strict';

  var $ = function (id) { return document.getElementById(id); };
  var MONTHS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
  // 1x1 transparent GIF — what the AOD overlay holds before a day with a
  // granule is selected, so it never has to point at a real day's raster
  var BLANK_PNG = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7';
  var DAYS = ['Sunday','Monday','Tuesday','Wednesday','Thursday','Friday','Saturday'];

  var D = {};          // loaded data
  var CATS = [];       // CPCB PM2.5 categories
  var map, panes = {};
  var layers = {};
  var markers = [], invMarkers = [], selRing = null;
  var distLayerByName = {};
  var charts = {};
  var idx = 0, selected = -1;
  var playing = false, dps = 8, lastT = 0, acc = 0, rafId = 0;
  var gapOn = false, tilesLive = false;   // vector basemap is the default
  var modelOn = false, modelShown = null; // model-estimate raster (data/model/<date>.png)
  var aodOn = false, aodShown = null;     // the ISO day the raster on screen is
  var aodReady = {};                      // png url -> decoded and in cache

  // ── helpers ────────────────────────────────────────────────────────────

  function catIndex(pm) {
    if (pm === null || pm === undefined) return -1;
    var v = Math.round(pm);
    for (var i = 0; i < CATS.length; i++) {
      if (CATS[i].hi === null || v <= CATS[i].hi) return i;
    }
    return CATS.length - 1;
  }
  function catColor(pm) { var i = catIndex(pm); return i < 0 ? '#5a6573' : CATS[i].color; }
  function catName(pm) { var i = catIndex(pm); return i < 0 ? 'No data' : CATS[i].name; }

  function fmtDate(iso) {
    var p = iso.split('-');
    return (+p[2]) + ' ' + MONTHS[+p[1] - 1] + ' ' + p[0];
  }
  function fmtShort(iso) {
    var p = iso.split('-');
    return (+p[2]) + ' ' + MONTHS[+p[1] - 1] + " '" + p[0].slice(2);
  }
  function num(v, d) {
    if (v === null || v === undefined) return '—';
    return d === 0 ? String(Math.round(v)) : v.toFixed(d === undefined ? 1 : d);
  }
  function esc(s) {
    return String(s).replace(/[&<>"]/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c];
    });
  }

  // ── boot ───────────────────────────────────────────────────────────────

  // Daily map images are packed into data/aod_images.json and data/model_images.json
  // (date -> base64 PNG). A day missing there falls back to its own PNG file.
  function packed(images, iso) {
    return images[iso] ? 'data:image/png;base64,' + images[iso] : null;
  }

  function load(url, asJson) {
    return fetch(url, { cache: 'no-store' }).then(function (r) {
      if (!r.ok) throw new Error(url + ' -> HTTP ' + r.status);
      return asJson === false ? r.text() : r.json();
    });
  }

  Promise.all([
    load('data/meta.json'),
    load('data/stations.json'),
    load('data/inventory.json'),
    load('data/daily.json'),
    load('data/up_districts.geojson'),
    load('data/up_state.geojson'),
    load('data/up_context.geojson'),
    load('data/aod.json'),
    load('data/aod_index.json'),
    load('data/model.json').catch(function () { return { available: false }; }),
    load('data/model_index.json').catch(function () { return null; }),
    load('data/aod_images.json').catch(function () { return {}; }),
    load('data/model_images.json').catch(function () { return {}; })
  ]).then(function (res) {
    D.model = res[9]; D.modelIndex = res[10];
    D.aodImages = res[11]; D.modelImages = res[12];
    D.meta = res[0]; D.stations = res[1]; D.inventory = res[2];
    D.daily = res[3]; D.districts = res[4]; D.state = res[5];
    D.context = res[6]; D.aod = res[7]; D.aodIndex = res[8];
    CATS = D.meta.categories;
    init();
    $('boot').classList.add('gone');
    setTimeout(function () { $('boot').remove(); }, 300);
  }).catch(function (e) {
    $('boot').innerHTML = '<div style="max-width:520px;text-align:center;line-height:1.6">' +
      '<b style="color:#e2574c">Could not load dashboard/data/</b><br>' + esc(e.message) +
      '<br><br><span style="color:#6a7786">Run <code>python build_data.py</code> from the project root, ' +
      'then serve this folder with <code>python -m http.server 8000</code>.</span></div>';
  });

  // ── model performance card: every number comes from data/model.json ─────

  function buildModelCard() {
    var m = D.model;
    if (!m || !m.available || !m.metrics) return;
    $('modelPanel').hidden = false;
    $('modelRun').textContent = m.run_label || '';
    $('modelSub').innerHTML = esc(m.model_label) + ' &middot; ' + esc(m.validation) + ' &middot; scores on held-out stations' +
      (m.grid_available && D.modelIndex ? '; daily grid estimates on the map layer' : '; no grid estimates yet (needs ERA5)');
    var x = m.metrics, cells = [
      [x.R2 != null ? x.R2.toFixed(2) : '–', 'R²'],
      [x.RMSE != null ? x.RMSE.toFixed(1) : '–', 'RMSE µg/m³'],
      [x.cat_acc != null ? Math.round(x.cat_acc * 100) + '%' : '–', 'CPCB category']
    ];
    $('modelGrid').innerHTML = cells.map(function (c) {
      return '<div class="mx"><span class="mx-n">' + esc(c[0]) + '</span><span class="mx-l">' + esc(c[1]) + '</span></div>';
    }).join('');
    $('modelFoot').hidden = true;  // folded into the subtitle to fit 1080p without scrolling
    if (!m.grid_available || !D.modelIndex) {
      $('lyrModelSub').textContent = 'not available — grid estimates need ERA5';
      return;
    }
    // grid estimates exist: enable the layer toggle
    var wrap = $('lyrModelWrap'), box = $('lyrModel');
    wrap.classList.remove('lyr-off');
    wrap.title = 'Daily PM2.5 estimated by ' + m.model_label + ' for every 0.1° cell (' + D.modelIndex.n_cells +
      ' cells). Estimates, not measurements; away from monitors they reflect regional background levels.';
    box.disabled = false; box.removeAttribute('aria-disabled');
    $('lyrModelSub').textContent = '0.1° daily estimate · follows the selected day';
  }

  // ── model-estimate raster, one PNG per day from data/model_index.json ──

  function modelSync() {
    if (!modelOn || !layers.model) return;
    var iso = D.meta.dates[idx], st = D.modelIndex.stats[iso];
    if (!st) { if (map.hasLayer(layers.model)) map.removeLayer(layers.model); modelShown = null; return; }
    if (modelShown !== iso) { layers.model.setUrl(packed(D.modelImages, iso) || D.modelIndex.dir + iso + '.png'); modelShown = iso; }
    if (!map.hasLayer(layers.model)) layers.model.addTo(map);
    $('lyrModelSub').textContent = 'mean ' + st.mean + ' µg/m³ · ' + st.pct_poor_or_worse + '% of cells Poor or worse';
  }

  function toggleModel(on) {
    modelOn = on;
    if (on) modelSync();
    else {
      if (layers.model && map.hasLayer(layers.model)) map.removeLayer(layers.model);
      modelShown = null;
      $('lyrModelSub').textContent = '0.1° daily estimate · follows the selected day';
    }
  }

  // ── init ───────────────────────────────────────────────────────────────

  function init() {
    D.n = D.meta.dates.length;
    precompute();
    buildStatics();
    buildMap();
    buildCharts();
    setChartData();
    wireControls();
    buildModelCard();

    var want = D.meta.dates.indexOf(D.meta.default_date);
    setIndex(want >= 0 ? want : D.n - 1, true);

    // handle for verify.py and for poking at the data from the console
    window.dash = { map: map, layers: layers, data: D,
                    goToDate: function (iso) { setIndex(D.meta.dates.indexOf(iso)); },
                    select: select };
  }

  /* Network-level aggregates of measured values, for the default chart:
     the mean across reporting stations, and the min–max spread of those
     same stations. No gap filling — days with no reports stay null. */
  function precompute() {
    var n = D.n, S = D.stations;
    D.netMean = new Array(n); D.netMin = new Array(n); D.netMax = new Array(n);
    D.netPm10 = new Array(n);
    for (var i = 0; i < n; i++) {
      var s = 0, c = 0, lo = Infinity, hi = -Infinity, s10 = 0, c10 = 0;
      for (var j = 0; j < S.length; j++) {
        var v = S[j].series.pm25[i];
        if (v !== null) { s += v; c++; if (v < lo) lo = v; if (v > hi) hi = v; }
        var w = S[j].series.pm10[i];
        if (w !== null) { s10 += w; c10++; }
      }
      D.netMean[i] = c ? +(s / c).toFixed(1) : null;
      D.netMin[i] = c ? lo : null;
      D.netMax[i] = c ? hi : null;
      D.netPm10[i] = c10 ? +(s10 / c10).toFixed(1) : null;
    }

    // x-axis ticks: the 1st of every other month
    D.xticks = [];
    for (var q = 0; q < n; q++) {
      var dd = D.meta.dates[q];
      if (dd.slice(8) === '01' && (+dd.slice(5, 7)) % 2 === 1) D.xticks.push(q);
    }

    // Jun–Sep monsoon spans, as [startIndex, endIndex] pairs on the date axis.
    D.monsoon = [];
    var run = null;
    for (var k = 0; k < n; k++) {
      var m = +D.meta.dates[k].slice(5, 7);
      var inM = m >= 6 && m <= 9;
      if (inM && run === null) run = k;
      if ((!inM || k === n - 1) && run !== null) { D.monsoon.push([run, inM ? k : k - 1]); run = null; }
    }
  }

  // ── static chrome ──────────────────────────────────────────────────────

  function buildStatics() {
    // PM2.5 legend
    $('legPmRows').innerHTML = CATS.map(function (c) {
      var rng = c.hi === null ? '> ' + (c.lo - 1) : c.lo + '–' + c.hi;
      return '<div class="leg-row"><span class="swatch" style="background:' + c.color +
        ';border-color:' + c.color + '"></span><span>' + esc(c.name) +
        '</span><span class="rng">' + rng + '</span></div>';
    }).join('');

    // AOD legend ramp, straight from the ramp build_data.py baked into the PNG
    var stops = D.aod.ramp.map(function (s) {
      return 'rgba(' + s.rgb.join(',') + ',' + s.a + ') ' + (s.t * 100).toFixed(0) + '%';
    }).join(',');
    $('legAodRamp').style.background =
      'linear-gradient(90deg,' + stops + '), repeating-linear-gradient(45deg,#11161e 0 5px,#161d27 5px 10px)';

    // How many study days actually have a granule. The slider can reach days
    // the satellite archive does not cover, and the UI has to say so.
    D.aodDays = D.aodIndex.days;
    D.aodHas = new Array(D.n);
    D.aodCount = 0;
    for (var ai = 0; ai < D.n; ai++) {
      var hit = Object.prototype.hasOwnProperty.call(D.aodDays, D.meta.dates[ai]);
      D.aodHas[ai] = hit;
      if (hit) D.aodCount++;
    }
    $('lyrAodSub').innerHTML = 'INSAT-3DS &middot; <b>' + D.aodCount + '</b> of ' +
      D.n + ' days downloaded';
    $('availLab').textContent = D.aodCount + ' day' + (D.aodCount === 1 ? '' : 's') +
      ' with an INSAT-3DS granule';
    $('avail').title = 'Days with an INSAT-3DS AOD granule: ' + D.aodCount +
      ' of ' + D.n + '. The rest were not downloaded and are drawn as nothing.';
    drawAvail();

    // fixed network cards
    var nw = D.meta.network;
    $('fxStations').textContent = nw.study_stations;
    $('fxDays').textContent = nw.station_days.toLocaleString('en-IN');
    $('fxCov').textContent = nw.mean_coverage_pct.toFixed(1) + '%';

    // coverage gap
    var dg = D.meta.districts;
    $('gapN').textContent = dg.without_station;
    $('gapTot').textContent = dg.total;
    $('lyrGapN').textContent = dg.without_station;
    $('legGapN').textContent = dg.without_station;
    $('legHasN').textContent = dg.with_station;
    $('gapInvN').textContent = nw.inventory_stations + '-station';

    var feats = D.districts.features.slice().sort(function (a, b) {
      return a.properties.name < b.properties.name ? -1 : 1;
    });
    $('waffle').innerHTML = feats.map(function (f, i) {
      var p = f.properties;
      return '<i class="wcell ' + (p.has_station ? 'has' : 'non') + '" data-d="' + esc(p.name) +
        '" title="' + esc(p.name) + ' — ' +
        (p.has_station ? p.n_stations + ' station' + (p.n_stations === 1 ? '' : 's') : 'no station') +
        '"></i>';
    }).join('');
    $('waffle').setAttribute('aria-hidden', 'false');
    $('waffle').addEventListener('click', function (e) {
      var c = e.target.closest('.wcell'); if (!c) return;
      focusDistrict(c.getAttribute('data-d'));
    });

    $('gapList').innerHTML = dg.without_list.map(function (n) {
      return '<div data-d="' + esc(n) + '">' + esc(n) + '</div>';
    }).join('');
    $('gapList').addEventListener('click', function (e) {
      var r = e.target.closest('[data-d]'); if (r) focusDistrict(r.getAttribute('data-d'));
    });

    // slider ticks at quarter starts
    var ticks = [];
    for (var i = 0; i < D.n; i++) {
      var d = D.meta.dates[i], m = +d.slice(5, 7);
      if (d.slice(8) === '01' && (m === 1 || m === 4 || m === 7 || m === 10)) {
        ticks.push('<span style="left:' + (100 * i / (D.n - 1)).toFixed(3) + '%">' +
          MONTHS[m - 1] + (m === 1 ? " '" + d.slice(2, 4) : '') + '</span>');
      }
    }
    $('ticks').innerHTML = ticks.join('');
    $('sEnd0').textContent = fmtShort(D.meta.dates[0]);
    $('sEnd1').textContent = fmtShort(D.meta.dates[D.n - 1]);
    $('slider').max = String(D.n - 1);
  }

  /* The availability strip under the slider: one mark per day that has an
     INSAT-3DS granule, on the same horizontal scale as the slider. With six
     granules from one day in the archive it is almost empty, which is the
     honest picture of Phase 1 sampling and the point of drawing it. Canvas,
     so 579 days stay crisp and cost one paint. */
  function drawAvail() {
    var cv = $('availCv'), box = cv.parentNode;
    var w = box.clientWidth, h = box.clientHeight;
    if (!w || !h) return;
    var dpr = window.devicePixelRatio || 1;
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
    var g = cv.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    g.fillStyle = '#1a2230';
    g.fillRect(0, 0, w, h);
    var mw = Math.max(1.5, w / D.n);
    g.fillStyle = '#4FA3D1';
    for (var i = 0; i < D.n; i++) {
      if (D.aodHas[i]) g.fillRect((w - mw) * i / (D.n - 1), 0, mw, h);
    }
  }

  // ── map ────────────────────────────────────────────────────────────────

  function mkPane(name, z) {
    map.createPane(name);
    map.getPane(name).style.zIndex = String(z);
    panes[name] = L.svg({ pane: name });
    return name;
  }

  function buildMap() {
    map = L.map('map', {
      zoomControl: true, attributionControl: true,
      minZoom: 5, maxZoom: 11, zoomSnap: 0.25, wheelPxPerZoomLevel: 140
    });
    map.attributionControl.setPrefix('');

    /* Pane order matters: with the vector basemap the district polygons are
       opaque land, so the AOD raster has to sit above the fills but below the
       outlines — otherwise the land hides the satellite layer entirely.
         basePane  neighbouring states + the UP halo
         landPane  district fills
         aodPane   INSAT-3DS raster
         linePane  district + state outlines
         gapPane   the no-station districts
         invPane   the other 50 CAAQMS stations
         (overlay) the 23 study stations
         selPane   the selection ring                                        */
    mkPane('basePane', 338);
    mkPane('landPane', 342);
    mkPane('aodPane', 350);
    mkPane('linePane', 356);
    mkPane('gapPane', 372);
    mkPane('invPane', 392);
    mkPane('selPane', 406);
    map.getPane('aodPane').style.pointerEvents = 'none';

    /* Basemap.
       The spec asked for CARTO dark tiles. As of this build every keyless
       CARTO basemap endpoint (basemaps.cartocdn.com, the Fastly legacy host,
       dark_all / dark_nolabels alike) returns a 2,513-byte "API KEY REQUIRED"
       watermark tile with HTTP 200, so it cannot be used unattended. The
       vector basemap below is therefore the primary one: it is built from the
       boundary GeoJSON in data/, looks identical online and offline, and can
       never degrade mid-demo. Raster tiles stay available as an opt-in
       underlay (Stadia's Alidade Smooth Dark, which still serves keyless
       requests from localhost) and remove themselves if they fail to load. */
    layers.tiles = L.tileLayer(
      'https://tiles.stadiamaps.com/tiles/alidade_smooth_dark/{z}/{x}/{y}{r}.png',
      { maxZoom: 20, detectRetina: false,
        attribution: '&copy; Stadia Maps &copy; OpenMapTiles &copy; OpenStreetMap' });

    var bad = 0;
    layers.tiles.on('tileload', function () { bad = 0; });
    layers.tiles.on('tileerror', function () {
      if (++bad >= 4 && map.hasLayer(layers.tiles)) {
        map.removeLayer(layers.tiles);
        $('lyrTiles').checked = false;
        setBasemap(false, true);
      }
    });
    window.addEventListener('offline', function () {
      if (map.hasLayer(layers.tiles)) {
        map.removeLayer(layers.tiles);
        $('lyrTiles').checked = false;
        setBasemap(false, true);
      }
    });

    // neighbouring states — context so UP does not float on an empty page
    layers.context = L.geoJSON(D.context, {
      pane: 'basePane', renderer: panes.basePane, interactive: false,
      style: { color: '#ffffff', weight: .5, opacity: .07,
               fillColor: '#0b1016', fillOpacity: 1, lineJoin: 'round' }
    }).addTo(map);

    // AOD raster — placed by cell edges; latitude in the HDF5 runs north→south
    // and the PNG's first row is the north edge, so no vertical flip. The
    // bounds are the same for every day (fixed 0.1° L2G grid), so one overlay
    // is reused and only its URL changes as the slider moves. It starts on a
    // blank pixel: until a day with a granule is selected there is nothing to
    // show, and a stale raster would be a lie about when it was measured.
    var b = D.aodIndex.bounds;
    layers.aod = L.imageOverlay(BLANK_PNG,
      [[b.south, b.west], [b.north, b.east]],
      { pane: 'aodPane', interactive: false, opacity: 1,
        alt: 'INSAT-3DS aerosol optical depth over Uttar Pradesh' });

    if (D.modelIndex) {
      var mb = D.modelIndex.bounds;
      layers.model = L.imageOverlay(BLANK_PNG, [[mb.south, mb.west], [mb.north, mb.east]],
        { pane: 'aodPane', interactive: false, opacity: 1, className: 'model-raster',
          alt: 'Model-estimated PM2.5 over Uttar Pradesh' });
    }

    // district land (below the raster) and district outlines (above it)
    layers.dist = L.geoJSON(D.districts, {
      pane: 'landPane', renderer: panes.landPane, interactive: false,
      style: districtStyle
    }).addTo(map);
    layers.dist.eachLayer(function (l) { distLayerByName[l.feature.properties.name] = l; });

    layers.distLines = L.geoJSON(D.districts, {
      pane: 'linePane', renderer: panes.linePane, interactive: false,
      style: { color: '#ffffff', weight: .55, opacity: .12, fill: false, lineJoin: 'round' }
    }).addTo(map);

    layers.gap = L.geoJSON(
      { type: 'FeatureCollection',
        features: D.districts.features.filter(function (f) { return !f.properties.has_station; }) },
      { pane: 'gapPane', renderer: panes.gapPane,
        style: { color: '#e2574c', weight: 1, opacity: .62, fillColor: '#e2574c', fillOpacity: .17,
                 dashArray: '3 3', lineJoin: 'round' },
        onEachFeature: function (f, l) {
          l.bindTooltip('<b>' + esc(f.properties.name) + ' district</b><br>' +
            '<span style="color:#e2574c">No air-quality monitoring station</span>',
            { className: 'st-tip', sticky: true });
          l.on('mouseover', function () { l.setStyle({ fillOpacity: .3, weight: 1.6, opacity: .95 }); });
          l.on('mouseout', function () { l.setStyle({ fillOpacity: .17, weight: 1, opacity: .62 }); });
        } });

    layers.halo = L.geoJSON(D.state, {
      pane: 'basePane', renderer: panes.basePane, interactive: false,
      style: { color: '#4FA3D1', weight: 6, opacity: .09, fill: false, lineJoin: 'round' }
    }).addTo(map);
    layers.state = L.geoJSON(D.state, {
      pane: 'linePane', renderer: panes.linePane, interactive: false,
      style: { color: '#aebccb', weight: 1.5, opacity: .62, fill: false, lineJoin: 'round' }
    }).addTo(map);

    // the other 50 CAAQMS stations in UP, no daily series in this phase
    D.inventory.forEach(function (s) {
      if (s.in_study) return;
      var m = L.circleMarker([s.lat, s.lon], {
        pane: 'invPane', renderer: panes.invPane,
        radius: 3, color: '#8ea0b4', weight: 1, opacity: .75,
        fillColor: '#8ea0b4', fillOpacity: .3
      });
      m.bindTooltip('<b>' + esc(shortName(s.name, s.city)) + '</b><br>' +
        '<span style="color:#9dabbb">' + esc(s.city) + ' &middot; ' + esc(s.district) + ' district</span><br>' +
        '<span style="color:#6a7786">In the 73-station inventory; not in the 23-station study set</span>',
        { className: 'st-tip', direction: 'top', offset: [0, -6] });
      invMarkers.push(m);
    });
    layers.inv = L.layerGroup(invMarkers);

    // the 23 study stations
    D.stations.forEach(function (s, j) {
      var m = L.circleMarker([s.lat, s.lon], {
        radius: 7, weight: 1.2, color: 'rgba(255,255,255,.8)',
        fillColor: '#5a6573', fillOpacity: .9, bubblingMouseEvents: false
      });
      m.bindTooltip('', { className: 'st-tip', direction: 'top', offset: [0, -9] });
      m.on('click', function () { select(selected === j ? -1 : j); });
      markers.push(m);
    });
    layers.stations = L.layerGroup(markers).addTo(map);

    selRing = L.circleMarker([0, 0], {
      pane: 'selPane', renderer: panes.selPane,
      radius: 13, weight: 1.6, color: '#4FA3D1', opacity: .95, fill: false, interactive: false
    });

    map.fitBounds(layers.state.getBounds(), { padding: [14, 14] });
    setTimeout(function () { map.invalidateSize(); drawAvail(); }, 60);
    window.addEventListener('resize', function () { map.invalidateSize(); drawAvail(); });
  }

  /* With the vector basemap the districts ARE the land, so they get an opaque
     fill. Over raster tiles they have to stay translucent or the tiles are
     pointless. Districts that do have a station pick up a faint accent wash
     while the coverage-gap layer is on, so the map reads as two states of the
     same question rather than one shaded blob. */
  function districtStyle(f) {
    var has = f.properties.has_station;
    if (tilesLive) {
      return { stroke: false, fillColor: has && gapOn ? '#4FA3D1' : '#ffffff',
               fillOpacity: has && gapOn ? .07 : 0 };
    }
    return { stroke: false, fillColor: has && gapOn ? '#1b3344' : '#151c26',
             fillOpacity: 1 };
  }

  function setBasemap(online, failed) {
    tilesLive = !!online;
    layers.context.setStyle({ fillOpacity: online ? 0 : 1, opacity: online ? 0 : .07 });
    layers.halo.setStyle({ opacity: online ? 0 : .09 });
    layers.dist.setStyle(districtStyle);
    layers.distLines.setStyle({ color: '#ffffff', weight: .55,
                                opacity: online ? .17 : .12, fill: false });
    layers.state.setStyle({ color: online ? '#cfdae6' : '#aebccb',
                            weight: 1.5, opacity: online ? .5 : .62, fill: false });
    var badge = $('basemapBadge');
    if (failed) {
      badge.hidden = false;
      badge.innerHTML = '<b>Tiles unavailable</b> &middot; using the built-in vector basemap';
      setTimeout(function () { badge.hidden = true; }, 6000);
    } else {
      badge.hidden = true;
    }
  }

  function focusDistrict(name) {
    var l = distLayerByName[name];
    if (!l) return;
    if (!gapOn) { $('lyrGap').checked = true; toggleGap(true); }
    map.fitBounds(l.getBounds(), { padding: [40, 40], maxZoom: 9 });
    var gl = null;
    if (map.hasLayer(layers.gap)) {
      layers.gap.eachLayer(function (x) { if (x.feature.properties.name === name) gl = x; });
    }
    if (gl) { gl.openTooltip(gl.getBounds().getCenter()); setTimeout(function () { gl.closeTooltip(); }, 2600); }
    [].forEach.call(document.querySelectorAll('.wcell'), function (c) {
      c.classList.toggle('hi', c.getAttribute('data-d') === name);
    });
  }

  function toggleGap(on) {
    gapOn = on;
    if (on) layers.gap.addTo(map); else map.removeLayer(layers.gap);
    $('legGap').hidden = !on;
    $('gapToggleLayer').classList.toggle('on', on);
    $('gapToggleLayer').textContent = on ? 'Hide on map' : 'Show on map';
    layers.dist.setStyle(districtStyle);
  }

  // ── charts ─────────────────────────────────────────────────────────────

  var bandsPlugin = {
    id: 'bands',
    beforeDatasetsDraw: function (chart, a, o) {
      var ca = chart.chartArea, x = chart.scales.x, ctx = chart.ctx;
      if (!ca || !o) return;
      ctx.save();
      ctx.beginPath(); ctx.rect(ca.left, ca.top, ca.right - ca.left, ca.bottom - ca.top); ctx.clip();
      (o.bands || []).forEach(function (b, i) {
        var x0 = x.getPixelForValue(b[0]), x1 = x.getPixelForValue(b[1]);
        ctx.fillStyle = 'rgba(123,163,196,.072)';
        ctx.fillRect(x0, ca.top, x1 - x0, ca.bottom - ca.top);
        if (o.bandLabel && x1 - x0 > 46) {
          ctx.fillStyle = 'rgba(157,171,187,.5)';
          ctx.font = '600 8px Inter, sans-serif';
          ctx.textAlign = 'center'; ctx.textBaseline = 'top';
          ctx.fillText('MONSOON', (x0 + x1) / 2, ca.top + 3);
        }
      });
      ctx.restore();
    },
    afterDatasetsDraw: function (chart, a, o) {
      var ca = chart.chartArea, x = chart.scales.x, y = chart.scales.y, ctx = chart.ctx;
      if (!ca || !o) return;
      ctx.save();
      if (o.threshold !== undefined && o.threshold !== null) {
        var yp = y.getPixelForValue(o.threshold);
        if (yp > ca.top && yp < ca.bottom) {
          ctx.strokeStyle = 'rgba(232,238,245,.5)'; ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
          ctx.beginPath(); ctx.moveTo(ca.left, yp); ctx.lineTo(ca.right, yp); ctx.stroke();
          ctx.setLineDash([]);
          var lbl = o.thresholdLabel || '';
          ctx.font = '500 9px Inter, sans-serif'; ctx.textBaseline = 'bottom'; ctx.textAlign = 'right';
          var w = ctx.measureText(lbl).width;
          ctx.fillStyle = 'rgba(10,14,20,.82)';
          ctx.fillRect(ca.right - w - 7, yp - 13, w + 6, 12);
          ctx.fillStyle = 'rgba(232,238,245,.72)';
          ctx.fillText(lbl, ca.right - 4, yp - 2);
        }
      }
      if (o.cursor !== undefined && o.cursor !== null) {
        var xp = x.getPixelForValue(o.cursor);
        if (xp >= ca.left - .5 && xp <= ca.right + .5) {
          ctx.strokeStyle = '#4FA3D1'; ctx.lineWidth = 1; ctx.globalAlpha = .9;
          ctx.beginPath(); ctx.moveTo(xp, ca.top); ctx.lineTo(xp, ca.bottom); ctx.stroke();
          ctx.globalAlpha = 1; ctx.fillStyle = '#4FA3D1';
          ctx.beginPath(); ctx.moveTo(xp, ca.top); ctx.lineTo(xp - 3.5, ca.top - 5);
          ctx.lineTo(xp + 3.5, ca.top - 5); ctx.closePath(); ctx.fill();
        }
      }
      ctx.restore();
    }
  };
  if (window.Chart) {
    Chart.register(bandsPlugin);
    Chart.defaults.font.family = "Inter, system-ui, sans-serif";
    Chart.defaults.font.size = 9.5;
    Chart.defaults.color = '#6a7786';
    Chart.defaults.animation = false;
    Chart.defaults.maintainAspectRatio = false;
  }

  function xTick(i) {
    var d = D.meta.dates[i];
    if (d.slice(8) !== '01') return '';
    var m = +d.slice(5, 7);
    if (m % 2 === 0) return '';
    return MONTHS[m - 1] + (m === 1 ? " '" + d.slice(2, 4) : '');
  }

  function segColor(ctx) {
    var v = ctx.p1.parsed.y;
    if (v === null || v === undefined) return 'rgba(0,0,0,0)';
    return catColor(v);
  }

  function baseOpts(threshold, thLabel) {
    return {
      responsive: true,
      parsing: false,
      normalized: true,
      interaction: { mode: 'index', intersect: false },
      layout: { padding: { top: 7, right: 2, bottom: 0, left: 0 } },
      plugins: {
        legend: { display: false },
        bands: { bands: D.monsoon, bandLabel: true, threshold: threshold,
                 thresholdLabel: thLabel, cursor: 0 },
        tooltip: {
          backgroundColor: 'rgba(10,14,20,.97)',
          borderColor: '#263141', borderWidth: 1, cornerRadius: 5,
          titleColor: '#e8eef5', bodyColor: '#9dabbb', padding: 9,
          titleFont: { size: 11, weight: '600' }, bodyFont: { size: 11 },
          displayColors: false, caretSize: 0,
          filter: function (it) { return !it.dataset.quiet; },
          callbacks: {
            title: function (it) { return fmtDate(D.meta.dates[it[0].parsed.x]); },
            label: function (it) {
              var v = it.parsed.y;
              return it.dataset.label + ': ' + num(v) + ' µg/m³' +
                (it.dataset.withCat ? '  ·  ' + catName(v) : '');
            }
          }
        }
      },
      scales: {
        x: {
          type: 'linear', min: 0, max: D.n - 1, offset: false,
          grid: { display: false }, border: { color: '#1d2531' },
          // only the ticks we want exist, so Chart.js never measures 579 of them
          afterBuildTicks: function (axis) { axis.ticks = D.xticks.map(function (i) { return { value: i }; }); },
          ticks: { autoSkip: false, maxRotation: 0, font: { size: 9 }, color: '#6a7786',
                   callback: function (v) { return xTick(v); } }
        },
        y: {
          beginAtZero: true, grid: { color: 'rgba(255,255,255,.05)', drawTicks: false },
          border: { display: false },
          ticks: { maxTicksLimit: 5, padding: 5, font: { size: 9 }, color: '#6a7786' }
        }
      },
      onClick: function (e, els, chart) {
        var xs = chart.scales.x;
        var v = Math.round(xs.getValueForPixel(e.x));
        if (v >= 0 && v < D.n) { stop(); setIndex(v); }
      }
    };
  }

  function pts(arr) {
    var out = new Array(arr.length);
    for (var i = 0; i < arr.length; i++) out[i] = { x: i, y: arr[i] };
    return out;
  }

  function buildCharts() {
    charts.pm = new Chart($('pmChart').getContext('2d'), {
      type: 'line',
      data: { datasets: [
        { label: 'Network mean', data: pts(D.netMean), withCat: true,
          borderWidth: 1.5, pointRadius: 0, pointHoverRadius: 3,
          pointHoverBackgroundColor: '#e8eef5', pointHoverBorderWidth: 0,
          borderColor: '#4FA3D1', tension: 0, spanGaps: false,
          segment: { borderColor: segColor } }
      ] },
      options: baseOpts(60, 'CPCB 60 µg/m³')
    });

    charts.pm10 = new Chart($('pm10Chart').getContext('2d'), {
      type: 'line',
      data: { datasets: [
        { label: 'PM10', data: pts(D.netPm10), borderWidth: 1.1, pointRadius: 0,
          pointHoverRadius: 3, borderColor: '#78899c', tension: 0, spanGaps: false }
      ] },
      options: (function () {
        var o = baseOpts(null, null);
        o.plugins.bands.bandLabel = false;
        o.layout.padding.top = 4;
        return o;
      })()
    });
  }

  var cursorTimer = 0, cursorPending = false;
  function pushCursor() {
    if (cursorPending) return;
    cursorPending = true;
    cursorTimer = setTimeout(function () {
      cursorPending = false;
      ['pm', 'pm10'].forEach(function (k) {
        if (!charts[k]) return;
        charts[k].options.plugins.bands.cursor = idx;
        charts[k].update('none');
      });
    }, 70);
  }

  function setChartData() {
    var st = selected >= 0 ? D.stations[selected] : null;
    var c = charts.pm, c2 = charts.pm10;

    if (st) {
      c.data.datasets[0].data = pts(st.series.pm25);
      c.data.datasets[0].label = 'PM2.5';
      c2.data.datasets[0].data = pts(st.series.pm10);
      $('chartTitle').innerHTML = esc(st.city) + ' &mdash; ' + esc(shortName(st.name, st.city));
      $('chartSub').innerHTML = 'Daily PM<sub>2.5</sub>, full period. Mean ' + num(st.pm25_mean) +
        ' &middot; peak ' + num(st.pm25_max) + ' µg/m³ &middot; ' + st.n_days +
        ' valid days (' + st.coverage.toFixed(1) + '%). Gaps are days under the 18-hour rule.';
      $('chart2Title').innerHTML = 'PM<sub>10</sub> &mdash; same station, separate axis';
      $('clearSel').hidden = false;
    } else {
      c.data.datasets[0].data = pts(D.netMean);
      c.data.datasets[0].label = 'Network mean';
      c2.data.datasets[0].data = pts(D.netPm10);
      $('chartTitle').innerHTML = 'All 23 stations &mdash; daily mean PM<sub>2.5</sub>';
      $('chartSub').innerHTML = 'Mean of the stations reporting each day. ' +
        'Click a station on the map for its own record.';
      $('chart2Title').innerHTML = 'PM<sub>10</sub> &mdash; network mean, separate axis';
      $('clearSel').hidden = true;
    }
    c.update('none');
    c2.update('none');
  }

  /* "Gomti Nagar, Lucknow - UPPCB" -> "Gomti Nagar": the city and the board
     are already shown next to it, so repeating them just eats the line. */
  function shortName(n, city) {
    var s = String(n).replace(/\s*-\s*[A-Z]{3,6}\s*$/, '').trim();
    if (city) s = s.replace(new RegExp(',\\s*' + city.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '$', 'i'), '');
    return s.trim();
  }

  // ── selection ──────────────────────────────────────────────────────────

  function select(j) {
    selected = j;
    if (j >= 0) {
      selRing.setLatLng([D.stations[j].lat, D.stations[j].lon]);
      if (!map.hasLayer(selRing)) selRing.addTo(map);
    } else if (map.hasLayer(selRing)) {
      map.removeLayer(selRing);
    }
    setChartData();
    paintMarkers();
  }

  // ── day rendering ──────────────────────────────────────────────────────

  function setIndex(i, force) {
    i = Math.max(0, Math.min(D.n - 1, i | 0));
    if (i === idx && !force) return;
    idx = i;
    $('slider').value = String(i);
    $('slider').style.setProperty('--pct', (100 * i / (D.n - 1)).toFixed(2) + '%');
    render();
  }

  function render() {
    var iso = D.meta.dates[idx], d = D.daily[idx];

    $('dateMain').textContent = fmtDate(iso);
    $('dateSub').textContent = DAYS[new Date(iso + 'T00:00:00Z').getUTCDay()] +
      ' · day ' + (idx + 1) + ' of ' + D.n;
    $('sideDate').textContent = fmtDate(iso);

    var tot = D.stations.length;
    $('kReport').textContent = d.n;
    $('kReportOf').textContent = '/ ' + tot;
    $('kReportSub').textContent = d.n < tot ? (tot - d.n) + ' station' +
      (tot - d.n === 1 ? '' : 's') + ' below the 18-hour rule' : 'full network reporting';

    $('kMean').textContent = d.mean === null ? '—' : num(d.mean);
    setChip($('kMeanChip'), d.mean);

    $('kPoor').textContent = d.n ? d.poor : '—';
    $('kPoorOf').textContent = d.n ? '/ ' + d.n : '';

    if (d.wi === null) {
      $('kWorst').textContent = '—';
      $('kWorstTxt').textContent = 'No data';
      $('kWorstDot').style.background = '#39434f';
    } else {
      var ws = D.stations[d.wi];
      $('kWorst').textContent = ws.city;
      $('kWorst').title = ws.name;
      $('kWorstTxt').textContent = num(d.wv) + ' µg/m³ · ' + catName(d.wv);
      $('kWorstDot').style.background = catColor(d.wv);
    }

    paintMarkers();
    pushCursor();
    aodSync();
    pushAod();
    modelSync();
  }

  function setChip(el, v) {
    if (v === null || v === undefined) {
      el.textContent = 'No data';
      el.style.background = '#18202c'; el.style.color = '#6a7786';
      return;
    }
    var c = catColor(v);
    el.textContent = catName(v);
    el.style.background = hexA(c, .17);
    el.style.color = lighten(c);
  }

  function hexA(hex, a) {
    var n = parseInt(hex.slice(1), 16);
    return 'rgba(' + ((n >> 16) & 255) + ',' + ((n >> 8) & 255) + ',' + (n & 255) + ',' + a + ')';
  }
  function lighten(hex) {
    var n = parseInt(hex.slice(1), 16);
    var r = (n >> 16) & 255, g = (n >> 8) & 255, b = n & 255;
    var f = function (x) { return Math.round(x + (255 - x) * .42); };
    return 'rgb(' + f(r) + ',' + f(g) + ',' + f(b) + ')';
  }

  function paintMarkers() {
    for (var j = 0; j < D.stations.length; j++) {
      var s = D.stations[j], se = s.series;
      var v = se.pm25[idx], v10 = se.pm10[idx];
      var has = v !== null;
      var sel = j === selected;

      markers[j].setStyle(has ? {
        radius: sel ? 8.5 : 7, weight: sel ? 1.8 : 1.2,
        color: sel ? '#ffffff' : 'rgba(255,255,255,.8)',
        fillColor: catColor(v), fillOpacity: .92, dashArray: null
      } : {
        radius: sel ? 8 : 6.5, weight: 1.5,
        color: sel ? '#9dabbb' : '#5f6b7a',
        fillColor: '#5f6b7a', fillOpacity: .07, dashArray: '2 2'
      });

      var rows =
        '<b>' + esc(shortName(s.name, s.city)) + '</b>' +
        '<div style="color:#6a7786;font-size:10.5px;margin:-1px 0 5px">' +
          esc(s.city) + ' · ' + esc(s.district) + ' district</div>';

      if (has) {
        rows += row('PM2.5', num(v) + ' µg/m³', catColor(v), catName(v));
      } else {
        rows += '<div style="color:#8e9aa8">PM<sub>2.5</sub> — no valid day ' +
                '<span style="color:#6a7786">(&lt; 18 h of data)</span></div>';
      }
      rows += row('PM10', v10 === null ? '—' : num(v10) + ' µg/m³');
      rows += row('Temp', se.t[idx] === null ? '—' : num(se.t[idx]) + ' °C');
      rows += row('RH', se.rh[idx] === null ? '—' : num(se.rh[idx]) + ' %');
      rows += row('Hours', (se.h25[idx] === null ? '—' : se.h25[idx] + ' h PM2.5') +
                           (se.h10[idx] === null ? '' : ' · ' + se.h10[idx] + ' h PM10'));
      rows += '<div style="margin-top:5px;padding-top:5px;border-top:1px solid #1d2531;' +
              'color:#6a7786;font-size:10px">' +
              (sel ? 'Click again to clear the chart selection' : 'Click for the full-period record') +
              '</div>';
      markers[j].setTooltipContent(rows);
    }
  }

  function row(k, v, col, extra) {
    return '<div style="display:flex;gap:10px"><span style="color:#6a7786;min-width:52px">' + k +
      '</span><span style="margin-left:auto;text-align:right">' + v +
      (col ? ' <span style="display:inline-block;width:7px;height:7px;border-radius:50%;' +
             'background:' + col + ';vertical-align:1px;margin-left:3px"></span>' +
             '<div style="color:' + lighten(col) + ';font-size:10px;line-height:1.2">' + extra + '</div>'
           : '') +
      '</span></div>';
  }

  // ── satellite raster, one day at a time ────────────────────────────────

  /* data/aod/<date>.png exists only for days build_data.py found a granule
     for. Everything below follows one rule: a day with no granule shows no
     raster and says so. Nothing is interpolated between days and nothing is
     carried forward. */

  function aodUrl(iso) {
    var day = D.aodDays[iso];
    return day ? packed(D.aodImages, iso) || D.aodIndex.dir + day.png : null;
  }

  // nothing on screen, and nothing claimed: the only safe state for a day
  // whose raster is missing or not decoded yet
  function hideAod() {
    if (map.hasLayer(layers.aod)) map.removeLayer(layers.aod);
    aodShown = null;
  }

  /* Decode off-screen before swapping. setUrl on its own keeps the previous
     image painted until the new one arrives, which during playback would put
     one day's raster on another day's date. */
  function preloadAod(url, cb) {
    if (aodReady[url]) { if (cb) cb(aodReady[url]); return; }
    var im = new Image();
    im.onload = function () { aodReady[url] = 'ok'; if (cb) cb('ok'); };
    im.onerror = function () { aodReady[url] = 'err'; if (cb) cb('err'); };
    im.src = url;
  }

  function showAodDay(iso) {
    var day = D.aodDays[iso];
    legendAod(iso, day, null);
    if (!aodOn) return;
    if (!day) { hideAod(); return; }

    var url = aodUrl(iso);
    var state = aodReady[url];
    if (state === 'ok') {
      if (aodShown !== iso) { layers.aod.setUrl(url); aodShown = iso; }
      if (!map.hasLayer(layers.aod)) layers.aod.addTo(map);
      var el = layers.aod.getElement();
      if (el) el.alt = 'INSAT-3DS aerosol optical depth over Uttar Pradesh, ' +
        fmtDate(iso) + ' ' + day.time_utc + ' UTC';
    } else if (state === 'err') {
      hideAod();
      legendAod(iso, day, 'err');
    } else {
      hideAod();                       // nothing on screen while it decodes
      preloadAod(url, function () {
        if (aodOn && D.meta.dates[idx] === iso) showAodDay(iso);
      });
    }
    preloadAhead();
  }

  /* Read ahead so playback does not blink. Scanning forward for the next days
     that actually have a granule, rather than the next calendar days, matters
     while the archive is sparse: at 8x the slider crosses 32 days a second
     and a fixed two-day lookahead would never reach the next raster in time. */
  function preloadAhead() {
    var got = 0;
    for (var j = idx + 1; j < D.n && j < idx + 400 && got < 3; j++) {
      if (!D.aodHas[j]) continue;
      preloadAod(aodUrl(D.meta.dates[j]), null);
      got++;
    }
  }

  function legendAod(iso, day, err) {
    var el = $('legAodFoot');
    // the ramp means nothing on a day with no raster, so it greys out
    $('legAod').classList.toggle('none', !day || !!err);
    if (!day) {
      el.innerHTML = '<b class="leg-none">No INSAT-3DS granule for this day</b>' +
        '<br>' + esc(fmtDate(iso)) + ' is not in the MOSDAC download — nothing is drawn.' +
        '<br><span class="leg-dim">' + D.aodCount + ' of ' + D.n + ' days ' +
        (D.aodCount === 1 ? 'has' : 'have') +
        ' a granule. No raster is carried forward from another day.</span>';
      return;
    }
    if (err) {
      el.innerHTML = '<b class="leg-none">Raster for this day failed to load</b>' +
        '<br><code>' + esc(D.aodIndex.dir + day.png) + '</code> could not be read.' +
        '<br><span class="leg-dim">Re-run <code>python build_data.py</code>.</span>';
      return;
    }
    var st = day.stats_over_up;
    el.innerHTML =
      'ISRO INSAT-3DS &middot; <code>3SIMG_L2G_AOD</code> &middot; ' +
      esc(day.time_utc) + ' UTC' +
      (day.n_granules > 1 ? ' <span class="leg-dim">(best of ' + day.n_granules +
       ' granules that day)</span>' : '') + '<br>' +
      esc(fmtDate(iso)) + ' &middot; ' + D.aodIndex.grid_deg + '° grid<br>' +
      st.valid_pct + '% of UP retrieved &middot; median ' + st.median +
      ' &middot; max ' + st.max;
  }

  /* Two halves, because a throttle that delays the swap would leave one day's
     raster sitting under another day's date for up to 70 ms of playback.

     aodSync is the immediate half and does the cheapest thing that is still
     true: swap to this day's image if it is already decoded, otherwise show
     nothing at all. A cached <img> src swap costs nothing even at 8x.        */
  function aodSync() {
    if (!aodOn) return;
    var iso = D.meta.dates[idx];
    if (aodShown === iso) return;
    var url = aodUrl(iso);
    if (url && aodReady[url] === 'ok') {
      layers.aod.setUrl(url);
      aodShown = iso;
      if (!map.hasLayer(layers.aod)) layers.aod.addTo(map);
    } else {
      hideAod();
    }
  }

  /* pushAod is the throttled half, on the same 70 ms as the chart cursor: the
     legend rewrite, the alt text, decoding a day that is not in cache yet and
     reading ahead so playback does not flicker. */
  var aodTimer = 0, aodPending = false;
  function pushAod() {
    if (!aodOn || aodPending) return;
    aodPending = true;
    aodTimer = setTimeout(function () {
      aodPending = false;
      showAodDay(D.meta.dates[idx]);
    }, 70);
  }

  // ── playback ───────────────────────────────────────────────────────────

  function tick(t) {
    if (!playing) return;
    if (!lastT) lastT = t;
    var dt = Math.min(0.25, (t - lastT) / 1000);
    lastT = t;
    acc += dt * dps;
    if (acc >= 1) {
      var step = Math.floor(acc); acc -= step;
      var next = idx + step;
      if (next >= D.n - 1) { setIndex(D.n - 1); stop(); return; }
      setIndex(next);
    }
    rafId = requestAnimationFrame(tick);
  }

  function play() {
    if (playing) return;
    if (idx >= D.n - 1) setIndex(0);
    playing = true; lastT = 0; acc = 0;
    $('play').classList.add('playing');
    $('play').setAttribute('aria-label', 'Pause');
    rafId = requestAnimationFrame(tick);
  }

  function stop() {
    if (!playing) return;
    playing = false;
    cancelAnimationFrame(rafId);
    $('play').classList.remove('playing');
    $('play').setAttribute('aria-label', 'Play through the study period');
  }

  // ── controls ───────────────────────────────────────────────────────────

  function wireControls() {
    $('play').addEventListener('click', function () { playing ? stop() : play(); });
    $('prevDay').addEventListener('click', function () { stop(); setIndex(idx - 1); });
    $('nextDay').addEventListener('click', function () { stop(); setIndex(idx + 1); });
    $('slider').addEventListener('input', function (e) { stop(); setIndex(+e.target.value); });

    $('speed').addEventListener('click', function (e) {
      var b = e.target.closest('button'); if (!b) return;
      dps = +b.getAttribute('data-dps');
      [].forEach.call($('speed').children, function (x) { x.classList.toggle('on', x === b); });
    });

    $('lyrStations').addEventListener('change', function (e) {
      if (e.target.checked) layers.stations.addTo(map);
      else { map.removeLayer(layers.stations); if (map.hasLayer(selRing)) map.removeLayer(selRing); }
      $('legPm').hidden = !e.target.checked;
    });
    $('lyrInventory').addEventListener('change', function (e) {
      if (e.target.checked) layers.inv.addTo(map); else map.removeLayer(layers.inv);
    });
    $('lyrGap').addEventListener('change', function (e) { toggleGap(e.target.checked); });
    $('gapToggleLayer').addEventListener('click', function () {
      $('lyrGap').checked = !gapOn; toggleGap(!gapOn);
    });
    $('lyrTiles').addEventListener('change', function (e) {
      if (e.target.checked) { layers.tiles.addTo(map); setBasemap(true); }
      else { map.removeLayer(layers.tiles); setBasemap(false); }
    });
    $('lyrModel').addEventListener('change', function (e) { toggleModel(e.target.checked); });
    $('lyrModelWrap').addEventListener('click', function (e) {
      var box = $('lyrModel');
      if (e.target === box || box.disabled) return;
      box.checked = !box.checked; toggleModel(box.checked);
    });
    $('lyrAod').addEventListener('change', function (e) {
      var on = e.target.checked;
      aodOn = on;
      if (on) showAodDay(D.meta.dates[idx]); else hideAod();
      $('legAod').hidden = !on;
      // the raster is light, so white hairlines vanish on top of it
      layers.distLines.setStyle(on
        ? { color: '#0a0f15', weight: .6, opacity: .22, fill: false }
        : { color: '#ffffff', weight: .55, opacity: tilesLive ? .17 : .12, fill: false });
    });

    $('gapListBtn').addEventListener('click', function () {
      var open = $('gapList').hidden;
      $('gapList').hidden = !open;
      this.setAttribute('aria-expanded', String(open));
      this.textContent = open ? 'Hide list' : 'List districts';
      this.classList.toggle('on', open);
    });

    $('clearSel').addEventListener('click', function () { select(-1); });

    document.addEventListener('keydown', function (e) {
      if (e.target.matches('input,textarea,select')) return;
      if (e.code === 'Space') { e.preventDefault(); playing ? stop() : play(); }
      else if (e.code === 'ArrowLeft') { stop(); setIndex(idx - (e.shiftKey ? 7 : 1)); }
      else if (e.code === 'ArrowRight') { stop(); setIndex(idx + (e.shiftKey ? 7 : 1)); }
      else if (e.code === 'Escape') { select(-1); }
    });
  }

})();
