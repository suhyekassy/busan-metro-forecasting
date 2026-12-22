# Busan Metro ridership forecasting

**Suhye Park** | Machine Learning team at Pusan National University

How many people will board at each station tomorrow, hour by hour? Our baseline averages the same hour and day of the week over the previous four weeks. We tested whether models could improve on that baseline using past ridership, holidays, weather and events such as baseball games and concerts.

## Results

We evaluated 981,120 station-hour observations from October 2025 through September 2026. Each forecast uses ridership available through the previous service day. The models with weather features use actual observations for the target day, so the comparison assumes perfect weather forecasts.

| Model | MAE | RMSE | MAPE |
| --- | ---: | ---: | ---: |
| Four-week average | 39.80 | 108.10 | 14.17% |
| XGBoost with calendar and ridership history (F3) | 27.25 | 73.62 | 8.99% |
| XGBoost with weather and event timing (F5) | 26.50 | 69.69 | 8.71% |
| Random forest with weather and event dates (F4) | 26.27 | 71.47 | 8.80% |

MAE and RMSE measure errors in boardings per station and hour. We calculated MAPE only for observations with at least 100 boardings. The [full results table](outputs/tables/06_final_results.csv) comes from the original team evaluation.

The original preprocessing assigned line 0 to five Line 1 stations with two-digit codes. We kept that calculation to reproduce the reported results. Step 07 corrects the codes and refits the final model. Its MAE changed from 26.50 to 26.47.

## Inputs

This code package excludes raw data. To reproduce the reported figures, place the six original UTF-8 CSV files under `data/raw/` using the paths below. The pipeline reads local files and has no download step. The team assembled both event files, so a calendar reconstructed from the sources may give different results.

| Path under `data/raw/` | Source | Rows |
| --- | --- | ---: |
| `subway/subway_20240101_20260930.csv` | Busan Transportation Corporation, Korean Public Data Portal dataset 3057229 | 224,898 |
| `weather/weather_20240101_20260930.csv` | Korea Meteorological Administration, hourly ASOS observations at Busan station 159 | 24,096 |
| `holiday/holidays_20240101_20261231.csv` | Korea Astronomy and Space Science Institute, Korean Public Data Portal dataset 15012690 | 57 |
| `kbo/kbo_lotte_home_20240101_20261010.csv` | Korea Baseball Organization, scheduled Lotte Giants home games including cancellations | 234 |
| `events/events_v2.csv` | Team calendar compiled from Busan city notices, organizers and news reports | 274 |
| `events/events_patch.csv` | Team corrections to event dates and nearby stations | 14 |

Keep the original Korean column names and station codes. [Step 01](scripts/01_preprocess.py) defines the schema, event verification rules and date handling. January 2024 supplies the initial ridership history. Training runs from February 2024 through June 2025 and validation covers July through September 2025.

## Run the analysis

The original team used Python 3.13.2 on Windows 11 with 16 GB of RAM. From the project root, run the following commands in PowerShell after supplying the six inputs.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/run_all.py
```

On macOS or Linux, use `.venv/bin/python` for the last two commands. Figures use Malgun Gothic for Korean labels. If needed, choose an installed Korean font in [src/common.py](src/common.py).

The seven scripts run in order and take about an hour on the original machine. They prepare data, explore patterns, compare models, tune settings, analyze errors, evaluate the final models and check the line codes. A full run writes intermediate files to `data/processed/` and regenerates `outputs/figures/` and `outputs/tables/`, including the results CSV in this package.
