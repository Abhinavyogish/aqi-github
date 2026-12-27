# Dashboard

A static map of measured and estimated PM2.5 for Uttar Pradesh. It works offline.

```bash
cd dashboard
python -m http.server 8000
```

Open <http://localhost:8000>.

| Layer | Shows |
|---|---|
| Monitoring stations | Measured daily PM2.5 at the 23 study stations |
| Full CAAQMS inventory | All 73 stations in the state |
| Districts with no station | The 54 unmonitored districts |
| Satellite AOD | INSAT-3DS aerosol depth, on 566 of 579 days |
| Model estimates | PG-KAN-GP daily PM2.5 on the 0.1° grid, all 579 days |
| Street basemap | Online tiles, off by default |

Station markers are measured values. The grid layer is a model estimate, scored on held-out stations in the Model performance card.

**Controls:** Space plays or pauses, the arrow keys step a day, and Shift + arrow steps a week. Click a station for its own record.

The daily map images are packed into `dashboard/data/aod_images.json` and `model_images.json`.

`build_data.py` rebuilds `dashboard/data/`. It needs the raw INSAT files, the model export from `../aqi-intern` and the boundaries downloaded by `fetch_geo.py`. `verify.py` takes screenshots with Playwright and checks the page for errors.
