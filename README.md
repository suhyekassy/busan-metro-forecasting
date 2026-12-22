# Busan Metro ridership forecasting

Can yesterday’s ridership tell us how many people will board at each station tomorrow? We compared a four-week average with models that also use the calendar, weather and event schedules.

**XGBoost reduced mean absolute error by 33.4%**, from 39.80 to 26.50 boardings per station per hour. Most of the improvement came from adding ridership history. The largest crowds were still hard to predict.

[Run the demo](#quick-start) / [Results](#test-results) / [Reproduce the experiment](#reproduce-the-experiment) / [Data sources](#data-sources)

![Hourly boardings at Sajik Station on scheduled home game days. At 21:00 the observed average was 1,612, compared with 1,188 for XGBoost and 760 for the four-week mean.](sajik.svg)

At Sajik Station, XGBoost picked up the peak on scheduled home game days but underestimated it by an average of **424 riders** between 9 and 10 p.m. The comparison includes cancellations because a forecast made the night before only has the schedule.

## Quick start

Python 3.13 and a CPU are enough for the demo. It generates two synthetic station histories locally, runs the [original preprocessing](scripts/01_preprocess.py) and fits a small Poisson XGBoost model using the [same feature set](src/common.py) as the final experiment. It does not download data.

```bash
git clone https://github.com/suhyekassy/busan-metro-forecasting.git
cd busan-metro-forecasting
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in PowerShell. Then run

```bash
python -m pip install -r requirements.txt
python reproduce.py demo
```

A successful demo prints two sets of scores for 29,184 training rows and 1,344 test rows. With the pinned versions on Windows, the synthetic MAEs were 24.49 and 13.54. These scores are only a check that the pipeline runs. Run `python -m unittest -v` for the offline tests, including the demo and checks for missing inputs or changed scores.

## Test results

The original test set covers **981,120 station hours** from October 2025 through September 2026. Each prediction uses ridership through the previous day. The baseline averages the same station, weekday and hour over the preceding four weeks.

| Model and features | MAE | RMSE | MAPE |
| --- | ---: | ---: | ---: |
| Four-week average | 39.80 | 108.10 | 14.17% |
| XGBoost F2, calendar and station | 46.36 | 107.11 | 14.23% |
| XGBoost F3, adding ridership history | 27.25 | 73.62 | 8.99% |
| XGBoost F3W, adding weather | 26.66 | 72.87 | 8.78% |
| XGBoost F4, adding scheduled events | 26.50 | 69.93 | 8.70% |
| **XGBoost F5, adding event timing** | **26.50** | **69.69** | **8.71%** |
| Random forest F4 | 26.27 | 71.47 | 8.80% |

MAE and RMSE are in boardings per station per hour. MAPE includes only hours with at least 100 boardings. Random forest had the lowest test MAE in this comparison. We selected F5 on validation data to capture the hours after events. F5 flags the two to four hours after each scheduled start.

**Weather assumption.** We used observed weather for the target day. A live system would need forecasts, so these results describe a retrospective experiment.

[All 13 comparisons](outputs/tables/06_final_results.csv) are included. To check all 39 saved values against the report and print a Markdown table, run `python verify_results.py`. This command uses only the Python standard library and does not train a model.

## Reproduce the experiment

The original six CSVs are required for the following commands. We did not redistribute the source data or the event calendars. If you have the team archive, you can use it directly. Replace `team.zip` with its local path.

```bash
# Check the six inputs without training
python reproduce.py benchmark --archive "team.zip" --check-only

# Refit the selected model and compute the four-week baseline
python reproduce.py benchmark --archive "team.zip"

# Repeat all seven stages, including tuning and error analysis
python reproduce.py full --archive "team.zip" --output-dir new-results
```

You can replace `--archive "team.zip"` with `--data-dir path/to/data/raw`. The runner verifies the size and SHA-256 digest of each original file before processing. It uses a temporary working directory and only runs the code in this repository.

The benchmark checks six metrics against the original results to two decimal places and prints the hourly averages behind the Sajik chart. The full run checks all 39 metrics. A mismatch returns a nonzero exit code. Use a new output directory to keep the tables and figures. Without `--output-dir` the temporary outputs are discarded.

### Evaluation protocol

| Period | Use | Station hours |
| --- | --- | ---: |
| January 2024 | Initialize lagged features | 83,328 |
| February 2024 to June 2025 | Training | 1,387,008 |
| July to September 2025 | Validation and model selection | 247,296 |
| October 2025 to September 2026 | Held-out test | 981,120 |

We refit the selected model on training and validation data together. The [model code](src/modeling.py) uses seed 42. The benchmark uses the 396 trees selected in [step 04](scripts/04_tuning.py) and the F5 features selected in [step 05](scripts/05_error_analysis.py). The original pipeline assigned line 0 to five stations with two-digit codes. [Step 07](scripts/07_check_line_code.py) corrects them and reports a separate sensitivity check, with MAE changing from 26.50 to 26.47.

The CPU demo and the two-model benchmark were tested on Windows with Python 3.13.9 and [these dependencies](requirements.txt). The original seven-stage run took about an hour on Windows with 16 GB RAM. It used Python 3.13.2, pandas 3.1.1, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1, XGBoost 3.4.1, Matplotlib 3.11.2 and PyArrow 26.0.1. The pinned environment above reproduced the baseline and F5 scores. A new tuning run can produce different scores. Korean plots use Malgun Gothic. To change the font, edit [setup_plot](src/common.py).

## Data sources

The panel covers 112 station codes and 1,004 service days. Paths below are relative to `data/raw/`. A rebuilt event calendar may differ from the original snapshot.

| Local path | Source |
| --- | --- |
| `subway/subway_20240101_20260930.csv` | Busan Transportation Corporation, Korean Public Data Portal dataset 3057229 |
| `weather/weather_20240101_20260930.csv` | Korea Meteorological Administration, hourly ASOS observations at Busan station 159 |
| `holiday/holidays_20240101_20261231.csv` | Korea Astronomy and Space Science Institute, Korean Public Data Portal dataset 15012690 |
| `kbo/kbo_lotte_home_20240101_20261010.csv` | Korea Baseball Organization, Lotte Giants home schedule |
| `events/events_v2.csv` | Team calendar from city announcements, organizers and local news |
| `events/events_patch.csv` | Team corrections to dates and nearby stations |

## Project

Team project by Suhye Park and classmates at Pusan National University. We earned the highest project score in the Machine Learning course.

[Portfolio](https://suhyekassy.github.io/#metro)
