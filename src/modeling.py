"""모델 만들기·학습·평가를 노트북들이 같은 방식으로 하도록 모은 함수."""
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from common import SEED, metrics

# ── 기본 설정값 (튜닝 전) ──────────────────────────────
XGB_PARAMS = dict(n_estimators=600, max_depth=8, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=SEED)
RF_PARAMS = dict(n_estimators=60, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=SEED)
RIDGE_ALPHA = 1.0

# 선형 모델에서 원-핫 인코딩할 범주형 변수 (숫자 크기에 의미가 없는 것)
CATEGORICAL = ["시", "dow", "역코드", "호선", "월"]


def make_model(kind, cols, params=None):
    params = params or {}
    if kind == "xgb":
        return XGBRegressor(**{**XGB_PARAMS, **params})
    if kind == "rf":
        return RandomForestRegressor(**{**RF_PARAMS, **params})
    if kind == "ridge":
        # 선형 모델 전용 전처리: 범주형 → 원-핫, 숫자형 → 빈칸 채우기(+빈칸 표시) → 표준화.
        # 파이프라인 안에 두어 기준값(중앙값·평균·표준편차)을 학습 데이터로만 정한다.
        cat = [c for c in cols if c in CATEGORICAL]
        num = [c for c in cols if c not in CATEGORICAL]
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
            ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
        ])
        return make_pipeline(pre, Ridge(alpha=params.get("alpha", RIDGE_ALPHA)))
    raise ValueError(kind)


def fit_predict(kind, cols, train, evals, params=None, target="승차", target_tf=None, early_stop=None):
    """train으로 학습하고 evals(데이터프레임 하나 또는 여러 개)를 예측. 음수 예측은 0으로 자른다.

    target_tf="log1p": log(1+승차)로 학습하고 예측을 되돌린다 (상대 오차 중심 학습).
    early_stop=(검증 데이터프레임, 라운드 수): XGBoost를 검증 오차가 더 줄지 않을 때 멈춘다.
    """
    t0 = time.time()
    params = dict(params or {})
    y = train[target].to_numpy(dtype=float)
    if target_tf == "log1p":
        y = np.log1p(y)
    fit_kw = {}
    if kind == "xgb" and early_stop is not None:
        es_df, rounds = early_stop
        y_es = es_df[target].to_numpy(dtype=float)
        if target_tf == "log1p":
            y_es = np.log1p(y_es)
        params["early_stopping_rounds"] = rounds
        fit_kw = dict(eval_set=[(es_df[cols], y_es)], verbose=False)
    model = make_model(kind, cols, params)
    model.fit(train[cols], y, **fit_kw)
    single = isinstance(evals, pd.DataFrame)
    preds = []
    for e in ([evals] if single else evals):
        p = model.predict(e[cols])
        if target_tf == "log1p":
            p = np.expm1(p)
        preds.append(np.clip(p, 0, None))
    return model, (preds[0] if single else preds), time.time() - t0


def segment_masks(d):
    """결과를 나눠 볼 구간. 행사 표시는 보정 행사표 기준."""
    return {
        "전체": np.ones(len(d), bool),
        "평일": (d["쉬는날"] == 0).to_numpy(),
        "주말": (d["주말"] == 1).to_numpy(),
        "공휴일": (d["공휴일"] == 1).to_numpy(),
        "평일 출퇴근(7~9시, 17~19시)": ((d["쉬는날"] == 0) & d["시"].isin([7, 8, 17, 18])).to_numpy(),
        "비 오는 시간": (d["비"] == 1).to_numpy(),
        "야구일 (사직역)": ((d["역명"] == "사직") & (d["야구"] == 1)).to_numpy(),
        "축제일 (인접역)": (d["축제"] == 1).to_numpy(),
        "콘서트일 (인접역)": (d["콘서트"] == 1).to_numpy(),
    }


def bootstrap_mae_diff(y, p_a, p_b, days, mask=None, n_boot=1000, seed=42):
    """B의 MAE − A의 MAE와 95% 신뢰구간. 날짜 단위로 다시 뽑는다(같은 날 시간대끼리는 오차가 연관돼 있으므로).

    음수면 B가 더 좋다(오차가 작다). 구간이 0을 포함하지 않으면 차이가 우연이라고 보기 어렵다.
    """
    y, p_a, p_b = (np.asarray(v, float) for v in (y, p_a, p_b))
    days = pd.Series(pd.to_datetime(np.asarray(days)))
    if mask is not None:
        m = np.asarray(mask, bool)
        y, p_a, p_b, days = y[m], p_a[m], p_b[m], days[m].reset_index(drop=True)
    g = pd.DataFrame({"d": days, "ea": np.abs(y - p_a), "eb": np.abs(y - p_b)}).groupby("d")
    s = g.agg(ea=("ea", "sum"), eb=("eb", "sum"), n=("ea", "size"))
    ea, eb, cnt = s["ea"].to_numpy(), s["eb"].to_numpy(), s["n"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    diffs = (eb[idx].sum(1) - ea[idx].sum(1)) / cnt[idx].sum(1)
    point = (eb.sum() - ea.sum()) / cnt.sum()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"차이(B−A)": point, "95% 하한": lo, "95% 상한": hi, "날짜 수": len(s)}


def evaluate(y, p, d):
    """전체 지표(MAE·RMSE·MAPE)와 구간별 MAE."""
    out = metrics(y, p)
    y, p = np.asarray(y), np.asarray(p)
    seg = {k: float(np.mean(np.abs(y[m] - p[m]))) if m.any() else np.nan for k, m in segment_masks(d).items()}
    return out, seg
