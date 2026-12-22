"""노트북들이 같이 쓰는 설정과 함수.

경로, 분할 기간, 평가지표, 변수 묶음, 그림 설정을 한 곳에 모아 두어
모든 노트북이 같은 기준으로 실험하도록 한다.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# ── 경로 ─────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]          # analysis/
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
for p in (PROC, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42

# ── 시간 순서 분할 (끝 날짜 포함) ──────────────────────
SPLITS = {
    "train": ("2024-02-01", "2025-06-30"),
    "val":   ("2025-07-01", "2025-09-30"),
    "test":  ("2025-10-01", "2026-09-30"),
}


def split_of(dates: pd.Series) -> pd.Series:
    """날짜마다 'train' / 'val' / 'test' / 'none'(2024년 1월) 라벨을 붙인다."""
    out = pd.Series("none", index=dates.index, dtype="object")
    for name, (a, b) in SPLITS.items():
        out[(dates >= a) & (dates <= b)] = name
    return out


# ── 평가지표 ──────────────────────────────────────────
MAPE_MIN = 100  # 실제값이 이 값 이상인 시간대만 MAPE 계산 (0 근처 값으로 나누는 문제 방지)


def metrics(y_true, y_pred, mape_min=MAPE_MIN) -> dict:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    m = y >= mape_min
    return {
        "MAE": float(np.mean(np.abs(y - p))),
        "RMSE": float(np.sqrt(np.mean((y - p) ** 2))),
        "MAPE": float(np.mean(np.abs(y[m] - p[m]) / y[m]) * 100),
    }


# ── 변수 묶음 ─────────────────────────────────────────
CAL_BASE = ["시", "dow", "주말", "역코드", "호선"]
CAL_EXTRA = ["공휴일", "쉬는날", "월", "연휴전날"]
LAG = ["lag_1d", "lag_7d", "mean_4w", "lag_52w"]
WEATHER = ["기온", "강수량", "비", "강수_3h"]
EVENT = ["콘서트", "야구", "축제", "행사저녁", "행사_7일전"]            # 보정 행사표 기준
EVENT_POST = ["야구후", "콘서트후", "축제후"]
EVENT_ORIG = ["원_" + c for c in EVENT]                                # 원본 행사표 기준 (비교용)
EVENT_POST_ORIG = ["원_" + c for c in EVENT_POST]

_BASE = CAL_BASE + CAL_EXTRA + LAG + WEATHER
FEATURE_SETS = {
    "F1": CAL_BASE,
    "F2": CAL_BASE + CAL_EXTRA,
    "F3": CAL_BASE + CAL_EXTRA + LAG,
    "F3W": _BASE,
    "F4": _BASE + EVENT,                       # 행사 (보정)
    "F4o": _BASE + EVENT_ORIG,                 # 행사 (원본) → 보강 효과 비교
    "F5": _BASE + EVENT + EVENT_POST,          # + 행사 종료 후
}
# 분석 전용 열 (모델 입력 금지): 하차(같은 시간대 값은 예측 시점에 모름), 야구취소(사후 정보)
NOT_FEATURES = ["하차", "야구취소"]


# ── 그림 설정 ─────────────────────────────────────────
# 색은 역할로 쓴다: 강조할 대상 = blue, 비교 기준 = grey, 둘째·셋째 계열 = orange, aqua
C = {
    "blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a",
    "grey": "#a8a7a0", "light": "#e6e5e0",
    "ink": "#0b0b0b", "ink2": "#52514e",
}


def setup_plot():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "Malgun Gothic",       # 윈도우 한글 글꼴
        "axes.unicode_minus": False,
        "figure.dpi": 110, "savefig.dpi": 200,
        "font.size": 10, "axes.titlesize": 12, "axes.titlelocation": "left", "axes.titleweight": "bold",
        "axes.labelcolor": C["ink2"], "xtick.color": C["ink2"], "ytick.color": C["ink2"],
        "axes.edgecolor": "#c3c2b7", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": C["light"], "grid.linewidth": 0.8,
        "lines.linewidth": 2, "legend.frameon": False,
    })
    return plt


def save_fig(fig, name: str):
    """보고서·발표용 그림을 outputs/figures 에 PNG로 저장한다."""
    path = FIG / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    return path
