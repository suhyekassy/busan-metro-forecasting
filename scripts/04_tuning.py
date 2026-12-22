"""04. 하이퍼파라미터 튜닝 (검증 기간)

notebooks/04_tuning.ipynb 와 같은 코드를 실행용 스크립트로 옮긴 것이다 (설명 문단은 주석으로 옮김).
노트북과 같은 결과 파일(outputs/tables, outputs/figures, data/processed)을 만든다.

실행: analysis 폴더에서  python scripts/04_tuning.py
"""
import sys

import matplotlib

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # 윈도우에서 결과를 파일로 저장할 때도 한글·기호가 깨지지 않게
matplotlib.use("Agg")  # 그림은 화면에 띄우지 않고 outputs/figures 에 저장한다


def show(obj):
    """노트북에서 셀 끝에 표시되던 표·값을 화면에 인쇄한다."""
    import pandas as pd
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        with pd.option_context("display.max_rows", 200, "display.max_columns", 50, "display.width", 200):
            print(obj.to_string() if isinstance(obj, pd.DataFrame) else obj.to_string())
    elif obj is not None:
        print(obj)
    print()



# ──────────────────────────────────────────────────────────────────────
# # 04. 하이퍼파라미터 튜닝 (검증 기간)
#
# **목적**: 모델 설정값을 검증 기간 성능으로 고른다. 시험 기간은 여전히 쓰지 않는다.
#
# | 대상 | 방법 |
# | --- | --- |
# | XGBoost | 무작위 탐색 10개 + 기본값. 트리 개수는 **조기 종료**(검증 MAE가 100라운드 동안 안 줄면 멈춤)로 정한다 |
# | XGBoost 학습 목표 | 제곱오차(기본) vs 예측 대상 로그 변환 vs 포아송(개수 데이터용) |
# | RandomForest | 설정 4개 비교 |
# | Ridge | 규제 강도 α 4개 비교 |
#
# - 특성: F4 (보정 행사표 전체 모델). 고른 설정은 모든 특성 묶음에 똑같이 쓴다.
# - 선택 기준: **검증 기간 MAE** (주 지표). RMSE·MAPE는 함께 보고한다.
# - 출력: `outputs/tables/04_*.csv`, `outputs/tables/04_best_params.json`, `data/processed/pred_val_04.parquet` (05 오류 분석용)

import sys, json, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from common import PROC, TAB, FEATURE_SETS, C, metrics, setup_plot, save_fig
from modeling import fit_predict, evaluate, XGB_PARAMS, RF_PARAMS, RIDGE_ALPHA

plt = setup_plot()
pd.set_option("display.width", 180)

df = pd.read_parquet(PROC / "dataset.parquet")
tr = df[df["split"] == "train"].reset_index(drop=True)
va = df[df["split"] == "val"].reset_index(drop=True)
y_va = va["승차"].to_numpy()
F4 = FEATURE_SETS["F4"]
print("학습", tr.shape, "/ 검증", va.shape)

# ──────────────────────────────────────────────────────────────────────
# ## 1. XGBoost 무작위 탐색
#
# | 설정값 | 뜻 | 후보 |
# | --- | --- | --- |
# | max_depth | 트리 깊이. 깊을수록 복잡한 조합을 배우지만 과적합 위험 | 6, 8, 10 |
# | learning_rate | 트리 하나가 고치는 폭. 작을수록 천천히, 트리가 많이 필요 | 0.05, 0.1 |
# | min_child_weight | 잎 하나에 필요한 최소 데이터 양. 클수록 드문 패턴을 덜 외움 | 1, 5, 20 |
# | subsample / colsample_bytree | 트리마다 쓰는 행·열 비율. 1보다 작으면 무작위성으로 과적합 억제 | 0.7, 0.8, 1.0 / 0.6, 0.8, 1.0 |
# | reg_lambda | 잎 값에 거는 L2 규제. 클수록 보수적 | 1, 5, 20 |
#
# 트리 개수는 최대 3,000개로 두고 조기 종료로 정한다.

space = {"max_depth": [6, 8, 10], "learning_rate": [0.05, 0.1], "min_child_weight": [1, 5, 20],
         "subsample": [0.7, 0.8, 1.0], "colsample_bytree": [0.6, 0.8, 1.0], "reg_lambda": [1, 5, 20]}
grid = list(itertools.product(*space.values()))
rng = np.random.default_rng(42)
picked = [dict(zip(space, grid[i])) for i in rng.choice(len(grid), 10, replace=False)]
LOG = TAB / "04_progress.log"     # 진행 상황 기록 (실행 중에도 이 파일을 열어 보면 몇 번째인지 알 수 있다)
LOG.write_text("", encoding="utf-8")
default = {k: XGB_PARAMS[k] for k in ["max_depth", "learning_rate", "subsample", "colsample_bytree"]}
default.update(min_child_weight=1, reg_lambda=1)
configs = [default] + picked

rows = []
for i, cfg in enumerate(configs):
    params = {**cfg, "n_estimators": 3000, "eval_metric": "mae"}
    model, pred, secs = fit_predict("xgb", F4, tr, va, params=params, early_stop=(va, 100))
    m = metrics(y_va, pred)
    rows.append({"설정": "기본값" if i == 0 else f"후보 {i}", **cfg, "트리 수": model.best_iteration + 1,
                 **{k: round(v, 2) for k, v in m.items()}, "초": round(secs)})
    line = f"{rows[-1]['설정']:>6} ({i + 1}/{len(configs)})  {cfg}  → MAE {m['MAE']:.2f}  트리 {model.best_iteration + 1}  ({secs:.0f}초)"
    print(line)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")

search = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
search.to_csv(TAB / "04_xgb_search.csv", index=False, encoding="utf-8-sig")
show(search)

best = search.iloc[0]
BEST_XGB = {k: (int(best[k]) if k in ("max_depth", "min_child_weight", "reg_lambda") else float(best[k])) for k in space}
BEST_XGB["n_estimators"] = int(best["트리 수"])
print("선택된 XGBoost 설정:", BEST_XGB)

s = search.sort_values("MAE", ascending=False).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(8, 4.6))
cols = [C["blue"] if n == best["설정"] else (C["orange"] if n == "기본값" else C["grey"]) for n in s["설정"]]
labels = [f"{r['설정']} (깊이 {int(r['max_depth'])}, 학습률 {r['learning_rate']})" for _, r in s.iterrows()]
ax.scatter(s["MAE"], range(len(s)), c=cols, s=60, zorder=3)
for i, v in enumerate(s["MAE"]):
    ax.text(v + 0.04, i, f"{v:.2f}", va="center", fontsize=8.5, color=C["ink2"])
ax.set_yticks(range(len(s)), labels)
ax.set_xlim(s["MAE"].min() - 0.3, s["MAE"].max() + 0.3)
ax.grid(axis="y", visible=True)
ax.grid(axis="x", visible=True)
ax.set_xlabel("검증 기간 MAE (명) — 왼쪽일수록 좋음")
ax.set_title("XGBoost 설정 후보별 검증 MAE (파랑 = 선택, 주황 = 기본값)")
save_fig(fig, "04_01_xgb_search")
plt.close("all")

# ──────────────────────────────────────────────────────────────────────
# ### 해석: XGBoost 탐색
#
# - 선택된 설정(후보 7: 깊이 10, 학습률 0.05, 잎 최소 가중치 1, 행·열 표본 0.8, L2 규제 5)은 검증 MAE 24.40으로 기본값(24.89)보다 2% 낮다.
# - **깊은 트리(깊이 10)가 상위권**이고 얕은 트리(깊이 6)는 트리를 240~913개 써도 중·하위권이다.
#   "어떤 날의 몇 시, 어느 역"처럼 여러 변수가 겹친 조합을 표현하려면 깊이가 필요하다는 뜻이다 (EDA 발견 2).
# - 상위 3개 설정은 조기 종료로 95~163개에서 멈췄다. 03에서 쓴 600개는 필요 이상이었다(기본값도 163개에서 멈춤).
# - 후보 간 차이는 1.3명 안이다. 튜닝 효과는 정보(특성)를 더한 효과(E2: 11명)보다 훨씬 작다.

# ──────────────────────────────────────────────────────────────────────
# ## 2. 학습 목표 비교
#
# 같은 설정에서 무엇을 줄이도록 학습할지만 바꾼다.
#
# | 학습 목표 | 뜻 | 예상 |
# | --- | --- | --- |
# | 제곱오차 (기본) | 틀린 인원의 제곱을 줄인다 | 큰 역·혼잡 시간대를 가장 신경 씀 |
# | 로그 변환 | log(1+승차)의 오차를 줄인다 = **비율 오차**를 줄인다 | 작은 역에 유리(MAPE↓), 큰 역에 불리할 수 있음(MAE↑) |
# | 포아송 | 승차를 "개수"로 보고 포아송 분포를 가정한다 | 개수 데이터에 맞는 가정. 중간 성격 |

obj_rows = {}
OBJ = {"제곱오차 (기본)": ({}, None), "로그 변환": ({}, "log1p"), "포아송": ({"objective": "count:poisson"}, None)}
for name, (extra, tf) in OBJ.items():
    params = {**{k: v for k, v in BEST_XGB.items() if k != "n_estimators"}, **extra, "n_estimators": 3000, "eval_metric": "mae"}
    model, pred, secs = fit_predict("xgb", F4, tr, va, params=params, target_tf=tf, early_stop=(va, 100))
    m, sg = evaluate(y_va, pred, va)
    obj_rows[name] = {**m, "트리 수": model.best_iteration + 1, "축제일 MAE": sg["축제일 (인접역)"],
                      "공휴일 MAE": sg["공휴일"], "출퇴근 MAE": sg["평일 출퇴근(7~9시, 17~19시)"]}
    print(f"{name:<10} MAE {m['MAE']:.2f}  RMSE {m['RMSE']:.2f}  MAPE {m['MAPE']:.2f}  ({secs:.0f}초)")
obj = pd.DataFrame(obj_rows).T.round(2)
obj.to_csv(TAB / "04_objective_compare.csv", encoding="utf-8-sig")
show(obj)

best_obj = obj["MAE"].idxmin()
OBJ_EXTRA, OBJ_TF = OBJ[best_obj]
BEST_XGB.update(OBJ_EXTRA)
BEST_XGB["n_estimators"] = int(obj.loc[best_obj, "트리 수"])
BEST_XGB["target_tf"] = OBJ_TF
print("선택된 학습 목표:", best_obj, "→ 최종 XGBoost 설정:", BEST_XGB)

fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
for ax, metric, unit in zip(axes, ["MAE", "RMSE", "MAPE"], ["명", "명", "%"]):
    v = obj[metric]
    ax.scatter(v.values, range(len(v)), c=[C["blue"] if n == best_obj else C["grey"] for n in v.index], s=70, zorder=3)
    for i, x in enumerate(v.values):
        ax.text(x, i + 0.22, f"{x:.2f}", ha="center", fontsize=9, color=C["ink2"])
    ax.set_yticks(range(len(v)), v.index if ax is axes[0] else [""] * len(v))
    ax.set_ylim(-0.6, len(v) - 0.3)
    pad = (v.max() - v.min()) * 0.4 + 0.05
    ax.set_xlim(v.min() - pad, v.max() + pad)
    ax.grid(axis="x", visible=True)
    ax.set_title(f"{metric} ({unit}) — 왼쪽이 좋음", fontsize=10)
fig.suptitle("학습 목표별 검증 성능 (파랑 = 선택)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
save_fig(fig, "04_02_objective")
plt.close("all")

# ──────────────────────────────────────────────────────────────────────
# ### 해석: 학습 목표
#
# - **로그 변환**은 MAPE가 가장 낮지만(8.07%) RMSE가 가장 크고(63.6) 출퇴근 MAE도 가장 나쁘다(38.9).
#   비율 오차를 줄이도록 학습하니 작은 역·한산한 시간대는 잘 맞히고, 큰 역·혼잡 시간대의 큰 오차는 덜 신경 쓴 결과다. 위에서 예상한 대로다.
# - **포아송**은 MAE가 가장 낮고(24.34) 축제일 MAE도 가장 낮다(171.2). 승차인원 같은 "개수" 데이터에 맞는 가정이 도움이 된 것으로 보인다.
# - 세 목표의 MAE 차이는 0.16명으로 작다. 주 지표(MAE) 기준 규칙대로 포아송을 고르되, 차이가 작다는 점을 함께 기록한다.

# ──────────────────────────────────────────────────────────────────────
# ## 3. RandomForest와 Ridge

rf_cfgs = [
    {"max_depth": 16, "min_samples_leaf": 5, "max_features": 1.0},
    {"max_depth": 24, "min_samples_leaf": 5, "max_features": 0.5},
    {"max_depth": 24, "min_samples_leaf": 20, "max_features": 1.0},
    {"max_depth": None, "min_samples_leaf": 10, "max_features": 0.5},
]
rf_rows = []
for cfg in rf_cfgs:
    _, pred, secs = fit_predict("rf", F4, tr, va, params=cfg)
    m = metrics(y_va, pred)
    rf_rows.append({**{k: ("제한 없음" if v is None else v) for k, v in cfg.items()}, **{k: round(v, 2) for k, v in m.items()}, "초": round(secs)})
    print(cfg, f"→ MAE {m['MAE']:.2f} ({secs:.0f}초)")
rf_tab = pd.DataFrame(rf_rows).sort_values("MAE").reset_index(drop=True)
rf_tab.to_csv(TAB / "04_rf_search.csv", index=False, encoding="utf-8-sig")
BEST_RF = rf_cfgs[[i for i, r in enumerate(rf_rows) if r["MAE"] == rf_tab.iloc[0]["MAE"]][0]]
print("선택된 RandomForest 설정:", BEST_RF)
show(rf_tab)

rg_rows = []
for a in [0.1, 1, 10, 100]:
    _, pred, secs = fit_predict("ridge", F4, tr, va, params={"alpha": a})
    rg_rows.append({"alpha": a, **{k: round(v, 2) for k, v in metrics(y_va, pred).items()}})
rg_tab = pd.DataFrame(rg_rows)
rg_tab.to_csv(TAB / "04_ridge_search.csv", index=False, encoding="utf-8-sig")
BEST_RIDGE = {"alpha": float(rg_tab.loc[rg_tab["MAE"].idxmin(), "alpha"])}
print("선택된 Ridge 설정:", BEST_RIDGE)
show(rg_tab)

# ──────────────────────────────────────────────────────────────────────
# ### 해석: RandomForest와 Ridge
#
# - **RandomForest**: 트리를 더 깊게(24) 하고 **나눌 때마다 변수의 절반만 후보로 보게**(max_features 0.5) 하자 MAE가 24.85 → 24.08로 좋아졌다.
#   변수 일부만 보게 하면 트리끼리 덜 닮게 되어, 평균을 낼 때 분산이 더 줄어든다 (배깅의 원리).
# - **Ridge**: 규제 강도 α를 0.1 → 100으로 바꿔도 MAE가 32.44~32.45로 그대로다. 데이터가 138만 행이라 규제가 거의 영향을 못 준다.
#   Ridge의 오차는 과적합(분산)이 아니라 **모형이 너무 단순한 데서 오는 편향**이다. 조합 효과를 표현할 수 없는 한 규제로는 고칠 수 없다.

# ──────────────────────────────────────────────────────────────────────
# ## 4. 튜닝 후 다시 비교 (검증 기간)
#
# 고른 설정으로 F3·F3W·F4·F5를 다시 학습해, 03에서 본 패턴(날씨는 비 오는 시간에만 도움, 야구일 악화와 F5의 회복)이 유지되는지 확인한다.
# 트리 개수는 위에서 정한 값으로 고정한다.

xgb_fixed = {k: v for k, v in BEST_XGB.items() if k != "target_tf"}
tuned, tuned_seg, P = {}, {}, {"p_base": va["mean_4w"].to_numpy()}
tuned["베이스라인 (4주 평균)"], tuned_seg["베이스라인 (4주 평균)"] = evaluate(y_va, P["p_base"], va)
for fs in ["F3", "F3W", "F4", "F5"]:
    _, pred, secs = fit_predict("xgb", FEATURE_SETS[fs], tr, va, params=xgb_fixed, target_tf=BEST_XGB["target_tf"])
    P[f"p_{fs}"] = pred
    tuned[f"XGB·{fs}"], tuned_seg[f"XGB·{fs}"] = evaluate(y_va, pred, va)
    print(f"XGB·{fs}  MAE {tuned[f'XGB·{fs}']['MAE']:.2f} ({secs:.0f}초)")
for name, kind, prm in [("RF·F4", "rf", BEST_RF), ("Ridge·F4", "ridge", BEST_RIDGE)]:
    _, pred, secs = fit_predict(kind, FEATURE_SETS["F4"], tr, va, params=prm)
    P[f"p_{kind}"] = pred
    tuned[name], tuned_seg[name] = evaluate(y_va, pred, va)
    print(f"{name}  MAE {tuned[name]['MAE']:.2f} ({secs:.0f}초)")

before = pd.read_csv(TAB / "03_results_val.csv", index_col=0)
map03 = {"XGB·F3": "E2 XGB·F3 +과거 승차", "XGB·F3W": "E3 XGB·F3W +날씨", "XGB·F4": "E4 XGB·F4 +행사(보정)",
         "XGB·F5": "개선 XGB·F5 +행사 종료 후", "RF·F4": "E5 RandomForest·F4", "Ridge·F4": "E5 Ridge·F4",
         "베이스라인 (4주 평균)": "E0 베이스라인: 4주 평균"}
comp = pd.DataFrame(tuned).T[["MAE", "RMSE", "MAPE"]].round(2)
comp.insert(0, "튜닝 전 MAE", [before.loc[map03[i], "MAE"] for i in comp.index])
comp.to_csv(TAB / "04_tuned_val.csv", encoding="utf-8-sig")
show(comp)

seg_t = pd.DataFrame(tuned_seg).T.round(1)
seg_t.to_csv(TAB / "04_tuned_segments_val.csv", encoding="utf-8-sig")
show(seg_t)

# ──────────────────────────────────────────────────────────────────────
# ### 해석: 튜닝 후 비교 (검증 기간)
#
# | 비교 | 튜닝 전 | 튜닝 후 |
# | --- | --- | --- |
# | F3 → F3W (날씨) 전체 MAE | 25.2 → 25.4 (나빠짐) | 24.8 → 24.6 (좋아짐) |
# | 야구일 MAE: F3W → F4 → F5 | 148.5 → 161.7 → 152.0 | 144.2 → 147.2 → 136.6 |
# | XGBoost vs RandomForest (F4) MAE | 24.9 vs 24.8 | 24.3 vs 24.1 |
#
# - 튜닝 후에는 **날씨 변수가 전체 MAE도 조금 줄인다.** 03에서 본 "다른 시간대의 잡음"은 기본 설정의 과적합 탓이었던 것으로 보인다.
# - **야구 변수가 야구일을 나쁘게 하고 F5가 회복시키는 패턴은 튜닝 후에도 그대로**다. 설정값이 아니라 변수 설계의 문제라는 뜻이다 (05에서 분석).
# - RandomForest는 튜닝 후 MAE가 XGBoost보다 0.26명 낮지만, RMSE(62.1 vs 61.7)와 축제일(234.0 vs 171.2)은 XGBoost가 낫다.
#   평소 시간대는 RandomForest, 드문 급증은 XGBoost가 강하다. 이 연구의 관심이 행사일 같은 급증이므로 **XGBoost를 주 모델로** 쓰고,
#   RandomForest는 비교 모델로 시험 기간에서 함께 평가한다.
# - **공휴일 MAE는 튜닝 후 올라갔다** (F4 45.0 → 48.4, F5 44.1 → 48.4). 다만 검증 기간의 공휴일은 광복절 하루(112개 역 × 24시간 = 2,688행)뿐이라
#   이 차이로 판단하지 않는다. 공휴일이 25일 있는 시험 기간에서 튜닝 전 설정과 나란히 확인한다 (06).

best_all = {"xgb": BEST_XGB, "rf": BEST_RF, "ridge": BEST_RIDGE,
            "선택 기준": "검증 기간(2025-07~09) MAE", "특성": "F4로 튜닝, 모든 특성 묶음에 동일 적용"}
(TAB / "04_best_params.json").write_text(json.dumps(best_all, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

keep = ["역번호", "역명", "날짜", "시", "dow", "승차", "쉬는날", "공휴일", "비", "야구", "축제", "콘서트", "야구취소", "행사저녁", "야구후"]
pv = va[keep].copy()
for k, v in P.items():
    pv[k] = np.asarray(v, dtype="float32")
pv.to_parquet(PROC / "pred_val_04.parquet", index=False)
print(json.dumps(best_all, ensure_ascii=False, indent=1, default=str))
