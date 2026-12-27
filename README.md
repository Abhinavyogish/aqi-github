# PM2.5 estimation for Uttar Pradesh without ground stations

54 of Uttar Pradesh's 75 districts have no air-quality monitoring station. This project estimates daily ground-level PM2.5 on a 0.1° (~10 km) grid over the whole state, using ISRO INSAT-3DS satellite data, ERA5 weather and 23 CPCB/UPPCB stations. The results are shown in an offline-capable web dashboard.

Study period: 1 March 2025 to 30 September 2026.

![Model estimates on the dashboard](aqi-dashboard/screenshots/model.png)

## Run the dashboard

Needs Python only, no packages.

```bash
cd aqi-dashboard/dashboard
python -m http.server 8000
```

Open <http://localhost:8000>.

## Method: PG-KAN-GP

1. **Gap filling.** LightGBM fills days when the satellite has no aerosol reading.
2. **Physics-guided KAN.** A Kolmogorov-Arnold Network predicts PM2.5 from aerosol, humidity, boundary-layer height and weather features.
3. **Gaussian process.** Kriging corrects errors near stations and gives an uncertainty for each estimate.

Station coordinates are never given to the second stage.

## Results

Scores are on stations held out of training (6-fold by station, 10,447 station-days).

| Model | R² | RMSE (µg/m³) | CPCB category accuracy |
|---|---|---|---|
| Linear regression | 0.289 | 30.6 | 53.3% |
| Plain KAN | 0.351 | 29.3 | 54.2% |
| PG-KAN | 0.400 | 28.1 | 54.7% |
| LightGBM | 0.406 | 28.0 | 55.7% |
| Random Forest | 0.441 | 27.1 | 57.1% |
| **PG-KAN-GP (used on the dashboard)** | **0.481** | **26.2** | **56.2%** |
| LightGBM-GP | 0.514 | 25.3 | 57.6% |

LightGBM-GP is slightly more accurate. PG-KAN-GP is used because its learned relationships can be plotted and inspected.

## Limitations

- Accuracy is uneven. PG-KAN-GP scores R² 0.57 in the NCR but -0.05 in the rest of the state.
- Very polluted days and city hotspots are under-predicted. The model has no emission or land-use inputs.
- It is not a forecasting model. Before kriging, no model scored above R² 0.16 on later months.
- Satellite aerosol depth is negatively correlated with PM2.5 at all 23 stations. Weather and season carry most of the skill.

## Layout

| Path | Contents |
|---|---|
| `aqi-dashboard/dashboard/` | The web app and its prepared data |
| `aqi-dashboard/build_data.py` | Builds the dashboard data |
| `aqi-intern/src/` | Data processing and models |
| `aqi-intern/data/` | Processed station, satellite and weather data |
| `aqi-intern/tools/` | Station data download and selection |
| `aqi-intern/reports/` | Scores and figures |

## Re-run the models

The processed data is included, so no API keys are needed. Use Python 3.14 on Windows. The KAN models are slow without an NVIDIA GPU: they took hours even on an RTX 5080.

```powershell
cd aqi-intern
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe run_all.py --from stage1
.venv\Scripts\python.exe src\predict_grid.py
.venv\Scripts\python.exe src\export_dashboard.py
```

- The published grid estimates are in `data/processed/grid_predictions_published/`.
- `predict_grid.py` is run separately because `run_all.py` skips it when the raw Copernicus files are absent.
- TabPFN needs a login. If it fails, the run logs the error and carries on. It was not part of the published results.
- The raw INSAT-3DS files (about 1 GB) are not included. They are only needed for `insat_daily.py`, `insat_audit.py` and `build_data.py`. Don't run `build_data.py` without them, because it replaces the satellite images already in the dashboard.

## Data sources

CPCB/UPPCB via OpenAQ, ISRO MOSDAC (INSAT-3DS), ERA5 via Open-Meteo, and geoBoundaries (CC BY 4.0). The dashboard bundles Leaflet, Chart.js and the Inter font under their own licences.
