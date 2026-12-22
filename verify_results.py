"""Check the Busan Metro test scores and print a Markdown comparison offline."""

import argparse
import csv
import math
import sys
from pathlib import Path


DEFAULT = Path(__file__).resolve().parent / "outputs/tables/06_final_results.csv"
METRICS = ("MAE", "RMSE", "MAPE")
BASELINE = "E0 베이스라인: 4주 평균"
FINAL = "개선 XGB·F5 +행사 종료 후"

# Keep the published scores independent of the CSV that step 06 overwrites.
# Each row holds an English label followed by MAE, RMSE and MAPE.
EXPECTED = {
    BASELINE: ("Four-week average", 39.80, 108.10, 14.17),
    "E0 베이스라인: 지난주": ("Previous week", 45.24, 131.19, 16.17),
    "E0 베이스라인: 작년 같은 날": ("52 weeks earlier", 43.63, 120.84, 15.44),
    "E1 XGB·F1 기본 달력": ("XGBoost F1, basic calendar", 53.39, 123.76, 17.48),
    "E1 XGB·F2 +달력 추가": ("XGBoost F2, extended calendar", 46.36, 107.11, 14.23),
    "E2 XGB·F3 +과거 승차": ("XGBoost F3, ridership history", 27.25, 73.62, 8.99),
    "E3 XGB·F3W +날씨": ("XGBoost F3W, weather", 26.66, 72.87, 8.78),
    "E4 XGB·F4o +행사(원본)": ("XGBoost F4o, original events", 26.55, 70.04, 8.71),
    "E4 XGB·F4 +행사(보정)": ("XGBoost F4, corrected events", 26.50, 69.93, 8.70),
    FINAL: ("XGBoost F5, event timing", 26.50, 69.69, 8.71),
    "E5 Ridge·F4": ("Ridge F4", 38.29, 95.48, 12.60),
    "E5 RandomForest·F4": ("Random forest F4", 26.27, 71.47, 8.80),
    "참고 XGB·F5 튜닝 전 설정": ("XGBoost F5, before tuning", 26.74, 67.45, 8.88),
}


def read_results(path):
    scores = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != ["실험", *METRICS]:
            raise ValueError("Expected columns 실험,MAE,RMSE,MAPE")
        for row in reader:
            if len(row) != 4:
                raise ValueError(f"Expected four columns on line {reader.line_num}")
            key = row[0]
            if key not in EXPECTED or key in scores:
                raise ValueError(f"Unknown or duplicate experiment on line {reader.line_num}: {key}")
            values = tuple(map(float, row[1:]))
            if not all(math.isfinite(v) and v >= 0 for v in values):
                raise ValueError(f"Invalid metric on line {reader.line_num}")
            scores[key] = tuple(round(v, 2) for v in values)
    missing = [label for key, (label, *_) in EXPECTED.items() if key not in scores]
    if missing:
        raise ValueError("Missing experiments: " + ", ".join(missing))
    if not scores[BASELINE][0]:
        raise ValueError("Four-week MAE must be positive for the comparison")
    return scores


def report(scores):
    baseline = scores[BASELINE][0]
    changes = []
    print("## Busan Metro test results\n")
    print("| Model | MAE | RMSE | MAPE | MAE reduction vs. four-week average |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for key, (label, *expected) in EXPECTED.items():
        mae, rmse, mape = scores[key]
        gain = f"{1 - mae / baseline:+.1%}" if key != BASELINE else "-"
        print(f"| {label} | {mae:.2f} | {rmse:.2f} | {mape:.2f}% | {gain} |")
        for metric, got, ref in zip(METRICS, scores[key], expected):
            if got != ref:
                changes.append(f"- {label} {metric} changed from {ref:.2f} to {got:.2f} ({got-ref:+.2f})")

    delta = scores[FINAL][0] - baseline
    if delta:
        direction = "reduced" if delta < 0 else "increased"
        print(f"\nCompared with the four-week average, XGBoost F5 {direction} MAE "
              f"by {abs(delta):.2f} boardings per station per hour.")
    else:
        print("\nXGBoost F5 matched the four-week average on MAE.")
    print("MAPE covers station hours with at least 100 boardings.")
    print("Models with weather features use observed weather for the forecast day.")
    if changes:
        print("\n### Differences from published scores\n")
        print(*changes, sep="\n")
        return 1
    print(f"\nAll {len(EXPECTED) * len(METRICS)} scores match the published values to two decimals.")
    return 0


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=DEFAULT,
                        help="Step 06 results CSV (default: bundled table)")
    args = parser.parse_args()
    try:
        scores = read_results(args.csv)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    return report(scores)


if __name__ == "__main__":
    raise SystemExit(main())
