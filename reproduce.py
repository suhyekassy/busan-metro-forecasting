"""Run the Busan Metro pipeline offline in a temporary working directory.

python reproduce.py demo
python reproduce.py benchmark --archive team.zip
python reproduce.py full --archive team.zip --check-only
python reproduce.py full --data-dir data/raw --output-dir new-results

The demo uses synthetic counts and a small XGBoost model. Full mode verifies
the exact six original inputs, runs all seven stages and checks the published
scores. Only the trusted scripts distributed with this project are executed.
"""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parent
SUBWAY = "subway/subway_20240101_20260930.csv"
WEATHER = "weather/weather_20240101_20260930.csv"
HOLIDAY = "holiday/holidays_20240101_20261231.csv"
BASEBALL = "kbo/kbo_lotte_home_20240101_20261010.csv"
EVENTS = "events/events_v2.csv"
PATCH = "events/events_patch.csv"

# Original UTF-8 CSV sizes in bytes and SHA-256 digests. Never extract a ZIP
# member by name. Write only checked bytes to the six fixed paths below.
INPUTS = {
    SUBWAY: (28065026, "b8f99a7a2df0a008181e6825ea24fbf51d080dacef8c6c4584f7d070775a0c18"),
    WEATHER: (3120737, "a10815f8f8215238c60cbfe5d92012a1602cada5ed2cc4a06b9a384f96fe295b"),
    HOLIDAY: (1336, "c12312c2063f46dda96685aa9dad9a9ef3c7ab961b3b2e9f0392f0e8ba44975f"),
    BASEBALL: (27247, "f908bc86737fbbe2b81c94a7c735c08dc2e1417744e7644f19b54bcd8baeab78"),
    EVENTS: (43024, "2c6ee746bfa8b0df3fdc1454ecfea335343cf8f7cb6427fa691206ff86f69bb5"),
    PATCH: (2692, "4b48fb39cef728237d0e1be877a4d7410b7382c0823885e48c641cd0c9932047"),
}


def stage_inputs(args, raw):
    """Use a local data/raw directory or a ZIP with any enclosing folder."""
    def check(name, stream):
        size, digest = INPUTS[name]
        data = stream.read(size + 1)
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Input differs from the original snapshot: {name}")
        if not args.check_only:
            (raw / name).write_bytes(data)

    if args.archive:
        with ZipFile(args.archive) as archive:
            for name in INPUTS:
                hits = [m for m in archive.infolist()
                        if m.filename == name or m.filename.endswith("/" + name)]
                if len(hits) != 1 or hits[0].file_size != INPUTS[name][0]:
                    raise ValueError(f"Expected exactly one original copy of {name} in the ZIP")
                with archive.open(hits[0]) as stream:
                    check(name, stream)
    else:
        base = args.data_dir.resolve(strict=True)
        for name in INPUTS:
            source = (base / name).resolve(strict=True)
            if not source.is_relative_to(base) or not source.is_file():
                raise ValueError(f"Expected a local file under the input directory: {name}")
            with source.open("rb") as stream:
                check(name, stream)
    print("All six input files match the original SHA-256 digests.", flush=True)


def synthetic_inputs(raw):
    """Generate two station series with daily rush hours and occasional spikes."""
    import numpy as np
    import pandas as pd

    def write(name, columns, rows):
        with (raw / name).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            writer.writerows(rows)

    rng = np.random.default_rng(42)
    days = pd.date_range("2024-01-01", "2025-10-28")
    hours = np.arange(1, 25)
    commute = np.exp(-((hours - 8) / 1.8)**2) + np.exp(-((hours - 18) / 2.1)**2)
    after_event = (hours >= 20) & (hours <= 22)
    ridership, weather, holidays, games, events, patch = [], [], [], [], [], []
    for i, date in enumerate(days):
        day = date.date()
        holiday, game, concert, festival = (i % k == 0 for k in (31, 11, 13, 19))
        if holiday:
            holidays.append([day, "Demo"])
        if game:
            games.append([day, "18:00", "Demo"])
            events.append([day, "18:00", "Game", "사직", "KBO홈경기", "확인"])
        if concert:
            events.append([day, "18:00", "Show", "Demo", "콘서트", "확인"])
        if festival:
            patch.append([day, "18:00", "Fair", "Demo", "축제", "공식확인", "Demo"])

        rain = (rng.random(24) < 0.1).astype(int)
        for h, r in zip(hours, rain):
            weather.append([date + pd.Timedelta(hours=int(h)), 15 + 8*np.sin(i/58), r])
        # The original baseball feature maps every home game to the label 사직.
        for code, station, has_event in [(101, "사직", game), (201, "Demo", concert or festival)]:
            rush = 90 if holiday or date.weekday() >= 5 else 270
            rate = (110 + code / 3 + rush * commute + 340 * has_event * after_event)
            rate *= np.where(hours < 5, 0.02, 1) * (1 - 0.2 * rain)
            for direction in ("승차", "하차"):
                counts = rng.poisson(rate)
                ridership.append([code, station, day, direction, counts.sum(), *counts])

    labels = [f"{h:02d}시-{h%24+1:02d}시" for h in hours]
    write(SUBWAY, ["역번호", "역명", "년월일", "구분", "합계", *labels], ridership)
    write(WEATHER, ["tm", "ta", "rn"], weather)
    write(HOLIDAY, ["날짜", "공휴일명"], holidays)
    write(BASEBALL, ["날짜", "시작시간", "결과"], games)
    fields = ["날짜", "시작시간", "행사명", "인접역", "분류", "검증"]
    write(EVENTS, fields, events)
    write(PATCH, [*fields, "보정유형"], patch)


def compare(work, raw, env, synthetic):
    """Fit the selected model once, without re-running the search."""
    if synthetic:
        print("Synthetic demo | seed 42 | two stations | no original data", flush=True)
        synthetic_inputs(raw)
    else:
        print("Original data | four-week average vs. selected XGBoost F5", flush=True)
    subprocess.run([sys.executable, "scripts/01_preprocess.py"], cwd=work, env=env,
                   check=True, stdout=subprocess.DEVNULL)

    sys.path.insert(0, str(work / "src"))
    import numpy as np
    import pandas as pd
    from common import FEATURE_SETS, metrics
    from modeling import fit_predict

    columns = [*FEATURE_SETS["F5"], "승차", "split", "역명"]
    data = pd.read_parquet(work / "data/processed/dataset.parquet", columns=columns)
    train = data[data["split"].isin(["train", "val"])].reset_index(drop=True)
    test = data[data["split"] == "test"].reset_index(drop=True)
    del data
    print(f"Training rows {len(train):,} | Test rows {len(test):,}", flush=True)
    expected = (29184, 1344) if synthetic else (1634304, 981120)
    if (len(train), len(test)) != expected:
        raise ValueError("Unexpected temporal split sizes")
    if synthetic:
        params = dict(objective="count:poisson", n_estimators=80, max_depth=5,
                      learning_rate=0.1, n_jobs=1, device="cpu")
    else:
        # XGBoost parameters selected on validation data in step 04.
        params = dict(objective="count:poisson", n_estimators=396, max_depth=10,
                      learning_rate=0.05, min_child_weight=1, subsample=0.8,
                      colsample_bytree=0.8, reg_lambda=5, device="cpu")
    _, pred, _ = fit_predict("xgb", FEATURE_SETS["F5"], train, test, params=params)
    print("Model                MAE     RMSE     MAPE (actual >= 100)")
    from verify_results import EXPECTED, BASELINE, FINAL, METRICS
    differences = []
    for name, values in [("4-week mean", test["mean_4w"]), ("XGBoost F5", pred)]:
        scores = metrics(test["승차"], values)
        if not np.isfinite(list(scores.values())).all():
            raise ValueError(f"Non-finite scores for {name}")
        print(f"{name:<16}{scores['MAE']:8.2f} {scores['RMSE']:8.2f} {scores['MAPE']:8.2f}%")
        if not synthetic:
            ref = EXPECTED[BASELINE if name == "4-week mean" else FINAL][1:]
            for metric, target in zip(METRICS, ref):
                if round(scores[metric], 2) != target:
                    differences.append(f"{name} {metric} differs from {target:.2f}")
    if not synthetic:
        subset = (test["역명"] == "사직") & (test["야구"] == 1)
        games = test.loc[subset, ["시", "승차", "mean_4w"]].copy()
        games["F5"] = pred[subset.to_numpy()]
        print("Sajik on scheduled home game days | mean boardings by hour")
        hourly = games.groupby("시")[["승차", "mean_4w", "F5"]].mean()
        hourly.index.name = "Hour"
        hourly.columns = ["Actual", "4-week mean", "F5"]
        print(hourly.to_string(float_format="{:.1f}".format))
        if differences:
            print("\n".join(differences), file=sys.stderr)
            return 1
        print("All six scores match the published benchmark to two decimals.")
    return 0


def run(args, work):
    raw = work / "data/raw"
    for name in INPUTS:
        (raw / name).parent.mkdir(parents=True, exist_ok=True)
    if args.mode != "demo":
        stage_inputs(args, raw)
        if args.check_only:
            return 0
        if args.mode == "full" and args.output_dir and args.output_dir.exists():
            raise ValueError("--output-dir must refer to a new directory")

    # common.py resolves paths from its own location, so execute a clean copy.
    for folder in ("scripts", "src"):
        (work / folder).mkdir()
        for path in (ROOT / folder).glob("*.py"):
            shutil.copyfile(path, work / folder / path.name)
    env = dict(os.environ, MPLCONFIGDIR=str(work / "mpl"), PYTHONDONTWRITEBYTECODE="1",
               PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES="")
    if args.mode in ("demo", "benchmark"):
        return compare(work, raw, env, synthetic=args.mode == "demo")

    subprocess.run([sys.executable, "scripts/run_all.py"], cwd=work, env=env, check=True)
    outputs = work / "outputs"
    if args.output_dir:
        shutil.copytree(outputs, args.output_dir)
        print(f"Saved tables and figures to {args.output_dir}", flush=True)
    result = outputs / "tables/06_final_results.csv"
    return subprocess.run([sys.executable, str(ROOT / "verify_results.py"), str(result)],
                          cwd=work, env=env).returncode


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("demo", help="run a quick experiment on generated data")
    benchmark = modes.add_parser("benchmark", help="refit only XGBoost F5 and compare it with the baseline")
    full = modes.add_parser("full", help="validate original data and repeat the full analysis")
    for mode in (benchmark, full):
        inputs = mode.add_mutually_exclusive_group(required=True)
        inputs.add_argument("--archive", type=Path, help="local ZIP containing the original CSVs")
        inputs.add_argument("--data-dir", type=Path, help="path to the original data/raw folder")
        mode.add_argument("--check-only", action="store_true", help="check input hashes and exit")
    full.add_argument("--output-dir", type=Path, help="save tables and figures to a new directory")
    args = parser.parse_args()
    try:
        with tempfile.TemporaryDirectory(prefix="metro-") as scratch:
            return run(args, Path(scratch))
    except (OSError, ValueError, ImportError, BadZipFile, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
