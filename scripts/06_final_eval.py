"""06. 최종 평가 (시험 기간, 한 번만)

notebooks/06_final_eval.ipynb 와 같은 코드를 실행용 스크립트로 옮긴 것이다 (설명 문단은 주석으로 옮김).
노트북과 같은 결과 파일(outputs/tables, outputs/figures, data/processed)을 만든다.

실행: analysis 폴더에서  python scripts/06_final_eval.py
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
# # 06. 최종 평가 (시험 기간, 한 번만)
#
# **목적**: 04에서 고른 설정과 05에서 정한 최종 모델로, **처음 보는 12개월(2025-10 ~ 2026-09)**을 평가한다. 보고서의 결과표는 이 노트북에서 나온다.
#
# - 학습: 학습 + 검증 기간 (2024-02 ~ 2025-09). 설정값은 04에서 정한 값을 그대로 쓴다 (다시 고르지 않는다).
# - 평가: 시험 기간. 이 결과를 보고 설정이나 변수를 바꾸지 않는다.
# - 차이의 신뢰도는 날짜 단위 부트스트랩(1,000회) 95% 구간으로 판단한다.
# - 출력: `outputs/tables/06_*.csv`, `outputs/figures/06_*.png`

import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from common import PROC, TAB, FEATURE_SETS, CAL_EXTRA, LAG, WEATHER, EVENT, EVENT_POST, C, metrics, setup_plot, save_fig
from modeling import fit_predict, evaluate, segment_masks, bootstrap_mae_diff

plt = setup_plot()
pd.set_option("display.width", 180)

best = json.loads((TAB / "04_best_params.json").read_text(encoding="utf-8"))
decision = json.loads((TAB / "05_decision.json").read_text(encoding="utf-8"))
XGB = {k: v for k, v in best["xgb"].items() if k != "target_tf"}
TF = best["xgb"].get("target_tf")
FINAL = decision["final_features"]
final_name = {"F5": "개선 XGB·F5 +행사 종료 후", "F4": "E4 XGB·F4 +행사(보정)"}[FINAL]
print("XGBoost:", best["xgb"], "\nRandomForest:", best["rf"], "\nRidge:", best["ridge"], "\n최종 특성:", FINAL)

df = pd.read_parquet(PROC / "dataset.parquet")
trv = df[df["split"].isin(["train", "val"])].reset_index(drop=True)
te = df[df["split"] == "test"].reset_index(drop=True)
y_te = te["승차"].to_numpy()
print("학습(학습+검증)", trv.shape, "/ 시험", te.shape)

RES, SEG, PRED = {}, {}, {}


def record(name, pred, secs=None):
    m, s = evaluate(y_te, pred, te)
    RES[name], SEG[name], PRED[name] = m, s, np.asarray(pred, float)
    t = f" ({secs:.0f}초)" if secs else ""
    print(f"{name:<28} MAE {m['MAE']:6.2f}  RMSE {m['RMSE']:6.2f}  MAPE {m['MAPE']:5.2f}%{t}")

# ──────────────────────────────────────────────────────────────────────
# ## 1. 전체 실험 (시험 기간)
#
# 마지막 행 **"참고 XGB·F5 튜닝 전 설정"**은 03의 기본 설정(트리 600개, 깊이 8, 제곱오차)으로 최종 특성(F5)을 학습한 결과다.
# 04의 튜닝 후 검증 기간 공휴일 MAE가 올라갔지만(F5 44.1 → 48.4), 검증 기간의 공휴일은 광복절 하루(112개 역 × 24시간 = 2,688행)뿐이라 판단할 수 없었다.
# 공휴일이 25일 있는 시험 기간에서 튜닝 전후를 나란히 확인한다. **참고용 비교이며, 이 결과를 보고 최종 모델을 바꾸지 않는다.**

record("E0 베이스라인: 4주 평균", te["mean_4w"])
record("E0 베이스라인: 지난주", te["lag_7d"])
record("E0 베이스라인: 작년 같은 날", te["lag_52w"])
for name, fs in [("E1 XGB·F1 기본 달력", "F1"), ("E1 XGB·F2 +달력 추가", "F2"), ("E2 XGB·F3 +과거 승차", "F3"),
                 ("E3 XGB·F3W +날씨", "F3W"), ("E4 XGB·F4o +행사(원본)", "F4o"), ("E4 XGB·F4 +행사(보정)", "F4"),
                 ("개선 XGB·F5 +행사 종료 후", "F5")]:
    _, pred, secs = fit_predict("xgb", FEATURE_SETS[fs], trv, te, params=XGB, target_tf=TF)
    record(name, pred, secs)
for name, kind in [("E5 Ridge·F4", "ridge"), ("E5 RandomForest·F4", "rf")]:
    _, pred, secs = fit_predict(kind, FEATURE_SETS["F4"], trv, te, params=best[kind])
    record(name, pred, secs)
# 참고: 튜닝 전 설정(modeling.py의 기본값, 03과 같음)으로 최종 특성을 학습
_, pred, secs = fit_predict("xgb", FEATURE_SETS[FINAL], trv, te)
record(f"참고 XGB·{FINAL} 튜닝 전 설정", pred, secs)

res = pd.DataFrame(RES).T.round(2)
res.index.name = "실험"
res.to_csv(TAB / "06_final_results.csv", encoding="utf-8-sig")
show(res)

order = ["E0 베이스라인: 4주 평균", "E1 XGB·F1 기본 달력", "E1 XGB·F2 +달력 추가", "E2 XGB·F3 +과거 승차",
         "E3 XGB·F3W +날씨", "E4 XGB·F4 +행사(보정)", "개선 XGB·F5 +행사 종료 후"]
labels = ["베이스라인\n(4주 평균)", "F1\n기본 달력", "F2\n+달력 추가", "F3\n+과거 승차", "F3W\n+날씨", "F4\n+행사", "F5\n+종료 후"]
mae = res.loc[order, "MAE"]
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.bar(labels, mae.values, color=[C["grey"]] + [C["blue"]] * (len(order) - 1), width=0.62)
ax.axhline(mae.iloc[0], color=C["ink2"], lw=1, ls="--")
ax.text(len(order) - 0.5, mae.iloc[0] + 0.6, f"베이스라인 {mae.iloc[0]:.1f}", ha="right", fontsize=9, color=C["ink2"])
for i, v in enumerate(mae.values):
    ax.text(i, v + 0.6, f"{v:.1f}", ha="center", fontsize=9, color=C["ink2"])
ax.set_ylabel("MAE (명)")
ax.set_title("정보를 하나씩 더할 때 시험 기간 MAE (2025-10 ~ 2026-09)")
save_fig(fig, "06_01_stepwise_mae_test")
plt.close("all")

# ──────────────────────────────────────────────────────────────────────
# ### 해석: 전체 결과
#
# - **최종 모델(XGBoost F5)의 시험 MAE는 26.5명**으로, 4주 평균 규칙(39.8명)보다 **33% 낮다.** RMSE는 108.1 → 69.7, MAPE는 14.2% → 8.7%.
# - **첫 번째 실패**: 달력만 준 모델(F1 53.4, F2 46.4)은 규칙보다 나쁘다. 검증 기간과 같은 결과다.
# - **가장 큰 개선**은 과거 승차 추가(F2 46.4 → F3 27.2)다. 이후 날씨(26.7), 행사(26.5)는 전체로는 작게 더해진다.
# - **모델 비교**: RandomForest(26.3)는 MAE가 XGBoost와 비슷하고, Ridge(38.3)는 규칙 수준에 그친다.
# - **튜닝 전후 (참고)**: 같은 F5에서 튜닝 전 설정은 MAE 26.74, 튜닝 후는 26.50이다. **공휴일 MAE는 46.7 → 44.8로 튜닝 후가 낫다.**
#   검증 기간(광복절 하루)에서 본 "튜닝 후 공휴일 악화"는 공휴일 25일의 시험 기간에서는 나타나지 않았다. 하루치 결과는 우연이었던 것으로 본다.
#   다만 RMSE는 튜닝 전(67.5)이 튜닝 후(69.7)보다 낮다. 튜닝 전 설정은 제곱오차를 줄이도록 학습해 큰 오차에 더 민감하고,
#   튜닝 후 설정은 포아송 목표를 MAE 기준으로 골랐기 때문으로 보인다. 어떤 지표를 주 지표로 삼느냐에 따라 설정 선택이 달라질 수 있다는 점을 함께 기록한다.

# ──────────────────────────────────────────────────────────────────────
# ## 2. 구간별 MAE (시험 기간)
#
# "보정 행사일"은 원본 행사표와 보정 행사표의 표시가 다른 행이다 (지스타 2025, 해맞이 2026, 취소된 예정 경기일 등).

diff_mask = (te["행사"] != te["원_행사"]).to_numpy()
seg = pd.DataFrame(SEG).T
seg["보정 행사일"] = [float(np.mean(np.abs(y_te[diff_mask] - PRED[k][diff_mask]))) for k in seg.index]
seg = seg.round(1)
n_rows = {k: int(m.sum()) for k, m in segment_masks(te).items()}
n_rows["보정 행사일"] = int(diff_mask.sum())
seg.loc["(행 수)"] = pd.Series(n_rows)
seg.to_csv(TAB / "06_final_segments.csv", encoding="utf-8-sig")
show(seg)

# ──────────────────────────────────────────────────────────────────────
# ## 3. 차이의 신뢰구간 (날짜 단위 부트스트랩 1,000회)
#
# "B − A"가 음수면 B가 더 좋다. 95% 구간이 0을 포함하지 않으면 우연이라고 보기 어렵다.

m = segment_masks(te)
comparisons = [
    ("베이스라인 → F3 (과거 승차 추가)", "E0 베이스라인: 4주 평균", "E2 XGB·F3 +과거 승차", "전체"),
    ("F2 → F3 (과거 승차 추가)", "E1 XGB·F2 +달력 추가", "E2 XGB·F3 +과거 승차", "전체"),
    ("F3 → F3W (날씨 추가)", "E2 XGB·F3 +과거 승차", "E3 XGB·F3W +날씨", "전체"),
    ("F3 → F3W (날씨 추가), 비 오는 시간", "E2 XGB·F3 +과거 승차", "E3 XGB·F3W +날씨", "비 오는 시간"),
    ("F3W → F4 (행사 추가)", "E3 XGB·F3W +날씨", "E4 XGB·F4 +행사(보정)", "전체"),
    ("F3W → F4 (행사 추가), 축제일", "E3 XGB·F3W +날씨", "E4 XGB·F4 +행사(보정)", "축제일 (인접역)"),
    ("F3W → F4 (행사 추가), 야구일", "E3 XGB·F3W +날씨", "E4 XGB·F4 +행사(보정)", "야구일 (사직역)"),
    ("원본 → 보정 행사표 (F4o → F4)", "E4 XGB·F4o +행사(원본)", "E4 XGB·F4 +행사(보정)", "전체"),
    ("원본 → 보정 행사표, 보정 행사일", "E4 XGB·F4o +행사(원본)", "E4 XGB·F4 +행사(보정)", "보정 행사일"),
    ("F4 → F5 (종료 후 변수)", "E4 XGB·F4 +행사(보정)", "개선 XGB·F5 +행사 종료 후", "전체"),
    ("F4 → F5, 야구일", "E4 XGB·F4 +행사(보정)", "개선 XGB·F5 +행사 종료 후", "야구일 (사직역)"),
    ("F4 → F5, 콘서트일", "E4 XGB·F4 +행사(보정)", "개선 XGB·F5 +행사 종료 후", "콘서트일 (인접역)"),
    ("XGBoost → RandomForest (F4)", "E4 XGB·F4 +행사(보정)", "E5 RandomForest·F4", "전체"),
    ("XGBoost → Ridge (F4)", "E4 XGB·F4 +행사(보정)", "E5 Ridge·F4", "전체"),
    ("튜닝 전 → 튜닝 후 (최종 특성)", f"참고 XGB·{FINAL} 튜닝 전 설정", final_name, "전체"),
    ("튜닝 전 → 튜닝 후 (최종 특성), 공휴일", f"참고 XGB·{FINAL} 튜닝 전 설정", final_name, "공휴일"),
]
rows = {}
for label, a, b, s in comparisons:
    mask = diff_mask if s == "보정 행사일" else (None if s == "전체" else m[s])
    rows[label] = bootstrap_mae_diff(y_te, PRED[a], PRED[b], te["날짜"], mask=mask)
ci = pd.DataFrame(rows).T
ci["판정"] = np.where(ci["95% 상한"] < 0, "B가 확실히 좋음", np.where(ci["95% 하한"] > 0, "B가 확실히 나쁨", "차이 불확실"))
ci = ci.round({"차이(B−A)": 2, "95% 하한": 2, "95% 상한": 2})
ci.to_csv(TAB / "06_ci.csv", encoding="utf-8-sig")
show(ci)

# ──────────────────────────────────────────────────────────────────────
# ### 해석: 구간별 결과와 신뢰구간
#
# **확실한 개선 (95% 구간이 0 미만)**
#
# | 정보 | 전체 MAE 변화 | 해당 구간 변화 |
# | --- | --- | --- |
# | 과거 승차 (F2 → F3) | −19.1명 | — |
# | 날씨 (F3 → F3W) | −0.6명 | 비 오는 시간 40.4 → 29.6 (−27%) |
# | 행사 (F3W → F4) | −0.15명 | 축제일 331.9 → 261.8 (−21%) |
# | 행사 종료 후 (F4 → F5) | 0.0명 (차이 없음) | 야구일 131.4 → 124.4 (−7.0명, 확실) |
#
# **확실하지 않은 것**
#
# - **행사표 보정**: 전체 MAE는 0.05명 줄어 통계적으로는 확실하지만 크기가 매우 작다. 보정된 날(12일)만 보면 204.9 → 175.1로 줄지만 날 수가 적어 구간이 넓다.
#   한편 야구일만 보면 원본 행사표(124.4)가 보정(131.4)보다 낫다. 보정 행사표는 **우천 취소된 예정 경기일**도 경기일로 표시하므로, 관중이 오지 않은 날을 높게 예측해 생긴 오차다.
#   원본처럼 "실제로 치른 경기"만 쓰면 이 오차는 없지만, 취소 여부는 전날 밤에 알 수 없는 정보다. **실제 운영 조건을 지키는 대가**로 보고한다.
# - **행사 정보와 야구일**: F3W → F4에서 야구일 MAE는 133.9 → 131.4로 조금 줄었지만 불확실하다. 검증 기간에서 본 "야구 변수가 오히려 나쁘게 한다"는 시험 기간에서는 약하게 나타났다.
# - **RandomForest vs XGBoost**: MAE 차이 −0.24명(95% −0.50 ~ +0.04)으로 불확실. RandomForest는 평일 출퇴근(34.9 vs 38.7)에 강하고,
#   XGBoost는 축제일(261.8 vs 351.0)·공휴일(44.7 vs 48.5)·큰 오차(RMSE 69.9 vs 71.5)에 강하다.
# - **Ridge**는 XGBoost보다 11.8명 나쁘고(확실), 공휴일 MAE가 100.1이다. 조합 효과를 표현하지 못하는 선형 모델의 한계다.
# - **튜닝 전 → 튜닝 후 (참고)**: 전체 −0.24명(95% −0.45 ~ −0.04), 공휴일 −1.94명(95% −3.95 ~ −0.05, 25일)으로 둘 다 튜닝 후가 확실히 낫지만 크기는 작다.

# ──────────────────────────────────────────────────────────────────────
# ## 4. Ablation: 최종 모델에서 묶음 하나씩 빼기 (시험 기간)

final_cols = FEATURE_SETS[FINAL]
abl = {f"최종 모델 ({FINAL})": RES[final_name]}
abl_seg = {f"최종 모델 ({FINAL})": SEG[final_name]}
for gname, grp in [("달력 추가 제외", CAL_EXTRA), ("과거 승차 제외", LAG), ("날씨 제외", WEATHER), ("행사 제외", EVENT + EVENT_POST)]:
    cols = [c for c in final_cols if c not in grp]
    _, pred, secs = fit_predict("xgb", cols, trv, te, params=XGB, target_tf=TF)
    abl[gname], abl_seg[gname] = evaluate(y_te, pred, te)
    print(f"{gname:<10} MAE {abl[gname]['MAE']:.2f} ({secs:.0f}초)")
key0 = f"최종 모델 ({FINAL})"
abl_tab = pd.DataFrame(abl).T[["MAE", "RMSE", "MAPE"]]
abl_tab["MAE 증가"] = abl_tab["MAE"] - abl_tab.loc[key0, "MAE"]
abl_tab = abl_tab.round(2)
abl_tab["관련 구간 MAE (최종 모델 → 제외)"] = [
    "", f"공휴일 {abl_seg[key0]['공휴일']:.1f} → {abl_seg['달력 추가 제외']['공휴일']:.1f}", "",
    f"비 오는 시간 {abl_seg[key0]['비 오는 시간']:.1f} → {abl_seg['날씨 제외']['비 오는 시간']:.1f}",
    f"축제일 {abl_seg[key0]['축제일 (인접역)']:.1f} → {abl_seg['행사 제외']['축제일 (인접역)']:.1f}"]
abl_tab.to_csv(TAB / "06_ablation.csv", encoding="utf-8-sig")
show(abl_tab)

inc = abl_tab["MAE 증가"].drop(key0)
fig, ax = plt.subplots(figsize=(8, 2.8))
ax.barh(inc.index[::-1], inc.values[::-1], color=C["blue"], height=0.55)
for i, v in enumerate(inc.values[::-1]):
    ax.text(v + 0.1, i, f"+{v:.1f}명", va="center", fontsize=9, color=C["ink2"])
ax.grid(axis="y", visible=False)
ax.grid(axis="x", visible=True)
ax.set_xlabel("빼면 늘어나는 MAE (명)")
ax.set_title(f"Ablation: 최종 모델({FINAL})에서 묶음을 뺄 때 MAE 증가 (시험 기간)")
save_fig(fig, "06_02_ablation_test")
plt.close("all")

# ──────────────────────────────────────────────────────────────────────
# ### 해석: ablation (시험 기간)
#
# - 과거 승차를 빼면 MAE가 **21.8명** 늘어난다. 이 모델의 핵심이다.
# - 달력 추가(공휴일 등)를 빼면 6.0명 늘고, 공휴일 MAE는 44.8 → 112.2로 2.5배가 된다.
# - 날씨(+0.6)와 행사(+0.2)는 전체로는 작지만, 빼면 비 오는 시간 MAE가 29.0 → 40.1, 축제일 MAE가 249.9 → 331.9로 나빠진다.
#   **드물지만 필요한 순간에 결정적인 정보**라는 검증 기간의 결론이 시험 기간에서도 유지된다.

# ──────────────────────────────────────────────────────────────────────
# ## 5. 분할 방식 비교 (시험 기간 크기)

pool = df[df["split"] != "none"].reset_index(drop=True)
rng = np.random.default_rng(42)
idx = rng.permutation(len(pool))
r_tr, r_te = pool.iloc[idx[:len(trv)]], pool.iloc[idx[len(trv):len(trv) + len(te)]]
_, pred_r, secs = fit_predict("xgb", final_cols, r_tr, r_te, params=XGB, target_tf=TF)
split_tab = pd.DataFrame({"시간 순서 분할 (실제 상황)": RES[final_name], "무작위 분할": metrics(r_te["승차"], pred_r)}).T.round(2)
split_tab.to_csv(TAB / "06_split_compare.csv", encoding="utf-8-sig")
show(split_tab)

# ──────────────────────────────────────────────────────────────────────
# 무작위 분할은 MAE 25.1, RMSE 64.8로 시간 순서 분할(26.5, 69.7)보다 각각 5%, 7% 좋게 나온다. 검증 기간(3%)보다 차이가 크다.
# 평가 날짜의 앞뒤 날을 학습에서 본 덕분이므로, 무작위 분할 성능은 실제 미래 예측 성능을 부풀린다.

# ──────────────────────────────────────────────────────────────────────
# ## 6. 야구일 시간대별 오차 (시험 기간)

g_mask = ((te["역명"] == "사직") & (te["야구"] == 1) & (te["야구취소"] == 0)).to_numpy()
gg = te.loc[g_mask, ["시", "승차"]].copy()
for k, col in [("E3 XGB·F3W +날씨", "F3W (행사 없음)"), ("E4 XGB·F4 +행사(보정)", "F4 (+행사)"), ("개선 XGB·F5 +행사 종료 후", "F5 (+종료 후)")]:
    gg[col] = PRED[k][g_mask]
prof = gg.groupby("시").mean()
err = prof.drop(columns="승차").sub(prof["승차"], axis=0)
hours = list(range(14, 25))
fig, ax = plt.subplots(figsize=(9.5, 3.8))
w = 0.27
for i, (col, colr) in enumerate(zip(err.columns, [C["grey"], C["orange"], C["blue"]])):
    ax.bar(np.array(hours) + (i - 1) * w, err.loc[hours, col], width=w - 0.02, color=colr, label=col)
ax.axhline(0, color=C["ink2"], lw=0.8)
ax.set_xticks(hours, [f"{h}시" for h in hours])
ax.set_ylabel("예측 - 실제 (명, 경기일 평균)")
ax.set_title(f"사직역 경기일 시간대별 오차 (시험 기간 {te.loc[g_mask, '날짜'].nunique()}일): 위 = 과대 예측")
ax.legend(loc="lower left", ncol=3)
save_fig(fig, "06_03_baseball_error_test")
plt.close("all")
show(prof.loc[hours].round(0).astype(int).T)

# ──────────────────────────────────────────────────────────────────────
# 검증 기간과 같은 패턴이다. F4는 경기 중인 18~19시대를 64~70명 과대 예측하고, F5는 이를 14~46명으로 줄인다.
# 세 모델 모두 경기가 끝나는 21시대 정점(실제 1,776명)을 560~980명 부족하게 예측한다. 관중 규모 정보 없이는 정점 크기를 맞히기 어렵다.

# ──────────────────────────────────────────────────────────────────────
# ## 7. 시험 기간 실패 사례 (최종 모델, 역·하루 합계)

te["p_final"] = PRED[final_name]
te["p_base"] = PRED["E0 베이스라인: 4주 평균"]
dd = (te.groupby(["역명", "날짜"])
        .agg(실제=("승차", "sum"), 최종모델=("p_final", "sum"), 베이스라인=("p_base", "sum"),
             야구=("야구", "max"), 야구취소=("야구취소", "max"), 축제=("축제", "max"), 콘서트=("콘서트", "max"),
             공휴일=("공휴일", "max"), 연휴전날=("연휴전날", "max"))
        .reset_index())
dd["오차(예측−실제)"] = dd["최종모델"] - dd["실제"]
dd["요일"] = dd["날짜"].dt.day_name().str[:3]
dd["표시"] = [", ".join([k for k in ["야구", "야구취소", "축제", "콘서트", "공휴일", "연휴전날"] if r[k] == 1]) or "-"
              for _, r in dd.iterrows()]
worst = dd.reindex(dd["오차(예측−실제)"].abs().sort_values(ascending=False).index).head(20)
worst = worst[["역명", "날짜", "요일", "실제", "최종모델", "베이스라인", "오차(예측−실제)", "표시"]].round({"실제": 0, "최종모델": 0, "베이스라인": 0, "오차(예측−실제)": 0})
worst.to_csv(TAB / "06_worst_days_test.csv", index=False, encoding="utf-8-sig")
show(worst)

# ──────────────────────────────────────────────────────────────────────
# ### 해석: 시험 기간 실패 사례와 원인
#
# 20건 중 18건이 **실제보다 적게** 예측한 경우다. 과대 예측 2건은 모두 서면역의 명절 연휴 중 하루다(추석 당일 2025-10-06, 설 연휴 첫날 2026-02-16). 드문 급증일에는 예측이 평소 쪽으로 끌려간다.
#
# | 유형 | 사례 (실제 → 예측, 명/일) | 원인 분류 | 개선 제안 |
# | --- | --- | --- | --- |
# | 전례 없는 대형 공연 | BTS 종합운동장 2026-06-12·13 (3.5만 → 1.1만, 3.6만 → 0.9만) | 데이터: 행사 규모 정보 없음 / 실험조건: 학습 기간에 이 규모 행사가 없음 | 관객 수·좌석 수 변수 |
# | 대형 축제의 규모와 범위 | 불꽃축제 2025-11-15 광안 (4.0만 → 2.3만)·금련산·수영, 행사표에 없는 서면·사상도 과소. 바다축제 2026-08-07 다대포해수욕장 (2.5만 → 0.9만) | 데이터: 규모(약 100만 명) 정보 없음, 인접역 밖까지 영향 | 규모 변수, 인접역 범위 확대 |
# | 명절 연휴 안의 날짜 차이 | 추석 당일 서면 2025-10-06 (2.97만 → 4.45만, 과대), 10/7·8 (과소). 설 연휴 첫날 서면 2026-02-16 (4.1만 → 5.2만, 과대) | 모델: 공휴일 변수가 연휴 첫날·명절 당일·귀경일을 구분 못함 / 실험조건: 2025 추석은 7일 연휴로 학습 기간에 없던 형태 | 연휴 몇째 날·연휴 길이 변수 |
# | 쇼핑·관광지의 공휴일 | 성탄절 2025-12-25 센텀시티 (4.1만 → 2.4만)·서면·해운대 | 모델: 공휴일을 역 구분 없이 "일요일처럼" 학습. 쇼핑·관광지는 공휴일에 오히려 붐빔 | 역 유형 × 공휴일 변수 |
# | 원인 미확인 급증 | 광안 2026-07-25 (3.0만 → 1.6만), 센텀시티 2026-08-01 | 데이터: 기록되지 않은 행사로 추정 | 행사 데이터 보강 |
#
# 검증 기간(05)에서 본 유형(대형 행사 규모, 여름 공휴일 관광지, 미기록 행사)이 시험 기간에서도 그대로 나타났다. 여기에 명절 연휴 형태가 추가됐다.

# ──────────────────────────────────────────────────────────────────────
# ## 8. 주 모델을 XGBoost로 한 이유
#
# 시험 기간 전체 MAE는 RandomForest(26.27)가 XGBoost(26.50)보다 0.24명 낮다. 그래도 XGBoost를 주 모델로 둔 근거를 정리한다 (같은 F4 특성, 시험 기간).
#
# | 지표 | RandomForest | XGBoost | 더 나은 쪽 |
# | --- | --- | --- | --- |
# | MAE (전체) | 26.27 | 26.50 | 차이 불확실 (95% 구간 −0.50 ~ +0.04, 3절) |
# | RMSE (큰 오차에 민감) | 71.47 | 69.93 | XGBoost |
# | MAPE (%) | 8.80 | 8.70 | XGBoost |
# | 축제일 MAE | 351.0 | 261.8 | XGBoost (−25%) |
# | 공휴일 MAE | 48.5 | 44.7 | XGBoost |
# | 야구일 MAE | 140.0 | 131.4 | XGBoost |
# | 평일 출퇴근 MAE | 34.9 | 38.7 | RandomForest |
#
# 1. **전체 MAE 차이는 우연과 구별되지 않는다.** 95% 구간이 0을 포함하므로 "RandomForest가 더 낫다"고 말할 수 없다.
# 2. **이 연구의 쓰임(증편·안전요원 배치)에 중요한 지표는 XGBoost가 낫다.** 사람이 몰리는 날(축제일·공휴일·야구일)과 큰 오차(RMSE)가 그렇다.
#    RandomForest는 트리 여러 개의 평균(배깅)이라 드문 급증이 평균에 묻히고, XGBoost는 앞 트리가 틀린 부분을 다음 트리가 고치는 부스팅이라 급증일에 강하다.
#    반대로 평일 출퇴근 같은 일상 패턴은 RandomForest가 낫다.
# 3. **이 선택은 시험 기간이 아니라 검증 기간 결과로 04에서 정했다.** 검증 기간에서도 RandomForest의 MAE가 조금 낮았지만(24.08 vs 24.34),
#    축제일 MAE(234.0 vs 171.2)와 RMSE(62.07 vs 61.70)를 근거로 XGBoost를 골랐다. 시험 기간 결과를 보고 모델을 바꾸지 않았다.

# ──────────────────────────────────────────────────────────────────────
# ## 9. 역 단위 사례: 부산대역
#
# 전체 평균이 한 역에서는 어떻게 나타나는지 부산대역으로 확인한다. 발표 결론에서 "다음 주 부산대역"을 예로 들기 위한 근거이기도 하다.
# 05에서 대학가 역은 방학이 시작될 때 많게, 개강할 때 적게 예측하는 경향을 보였으므로, 시험 기간 1년의 주별 편향도 함께 본다.

st = te[te["역명"] == "부산대"].copy()
pnu = pd.DataFrame({
    "부산대역 · 최종 모델": metrics(st["승차"], st["p_final"]),
    "부산대역 · 베이스라인(4주 평균)": metrics(st["승차"], st["p_base"]),
    "112개 역 전체 · 최종 모델": RES[final_name],
}).T.round(2)
pnu["시간당 평균 승차"] = [st["승차"].mean(), st["승차"].mean(), te["승차"].mean()]
pnu = pnu.round(1)

w8 = st[(st["쉬는날"] == 0) & (st["시"] == 8)]
e8 = w8["p_final"] - w8["승차"]
am8 = pd.Series({"평일 수": len(w8), "평균 실제 (명)": w8["승차"].mean(), "평균 예측 (명)": w8["p_final"].mean(),
                 "MAE (명)": e8.abs().mean(), "평균 (예측 − 실제) (명)": e8.mean(),
                 "MAPE (%)": (e8.abs() / w8["승차"]).mean() * 100}).round(1)
print("평일 8시대 (8:00~8:59)")
print(am8.to_string())
pnu.to_csv(TAB / "06_pnu_station.csv", encoding="utf-8-sig")
show(pnu)

# 주별 편향: 평일만, (예측 합 − 실제 합) / 실제 합 × 100. 05의 대학가 역 분석과 같은 정의
day = st[st["쉬는날"] == 0].copy()
day["주"] = day["날짜"].dt.to_period("W-SUN").dt.start_time
wk = day.groupby("주").agg(평일수=("날짜", "nunique"), 실제=("승차", "sum"), 예측=("p_final", "sum"))
wk["편향(%)"] = (wk["예측"] - wk["실제"]) / wk["실제"] * 100
wk.round(1).to_csv(TAB / "06_pnu_weekly_bias.csv", encoding="utf-8-sig")

marks = {pd.Timestamp("2025-12-15"): "12월 셋째 주", pd.Timestamp("2026-03-02"): "3월 첫 주", pd.Timestamp("2026-06-22"): "6월 넷째 주"}
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.axhspan(-4, 4, color=C["light"], zorder=0)
ax.plot(wk.index, wk["편향(%)"], color=C["grey"], marker="o", ms=3.5, lw=1.2)
for d, label in marks.items():
    v = wk.loc[d, "편향(%)"]
    ax.scatter([d], [v], color=C["blue"], s=45, zorder=3)
    ax.annotate(f"{label} {v:+.1f}%".replace("−", "-"), (d, v), textcoords="offset points",
                xytext=(0, 9 if v > 0 else -15), ha="center", fontsize=9, color=C["ink"])
ax.axhline(0, color=C["ink2"], lw=0.8)
ax.set_ylim(wk["편향(%)"].min() - 4, wk["편향(%)"].max() + 4)
ax.text(0.01, 0.96, "위 = 많게 예측, 아래 = 적게 예측 · 회색 띠 = ±4%", transform=ax.transAxes, va="top", fontsize=9, color=C["ink2"])
ax.set_ylabel("평일 예측 - 실제 (실제 대비 %)")
ax.set_title("부산대역 주별 예측 편향 (최종 모델, 시험 기간 평일)")
save_fig(fig, "06_04_pnu_weekly_bias")
plt.close("all")
show(wk.loc[list(marks), ["평일수", "실제", "예측", "편향(%)"]].round(1))

# ──────────────────────────────────────────────────────────────────────
# ### 해석: 부산대역
#
# - **오차 크기**: 부산대역의 MAE는 42.8명, MAPE는 7.6%다 (베이스라인 73.5명, 14.4%). MAE가 전체(26.5명)보다 큰 것은 부산대역이 큰 역이라서다(시간당 평균 606명, 전체 약 333명).
#   비율(MAPE)로는 전체(8.7%)보다 잘 맞힌다.
# - **평일 8시대** (242일): 평균 실제 승차는 1,340명이고, 평균 55명(4.2%) 틀린다. 예측 − 실제의 평균은 −12명으로 거의 치우치지 않는다.
# - **주별 편향**: 53주 중 44주가 ±4% 안이다. 가장 크게 벗어난 것은 **3월 첫 주(개강 무렵, −11.2%, 적게 예측)**이고,
#   3월 둘째 주(−6.6%)와 8월 마지막 주(2학기 개강 무렵, −6.9%)도 적게 예측했다. 많게 예측한 주는 **6월 넷째 주(방학 시작 무렵, +5.6%)** 하나다.
#   12월 셋째 주(2025-12-15 ~ 19)는 −1.4%로 거의 맞혔다.
# - **학기 전환과의 관계**: 개강 무렵 과소 예측은 검증 기간(2025년 9월, 05)과 시험 기간(2026년 3월, 2026년 8월 말)에 모두 나타났다.
#   방학 시작 무렵의 과대 예측은 여름(검증 기간 7월 초, 시험 기간 6월 말)에만 보이고, 겨울(12월)에는 뚜렷하지 않다.
#   "최근 4주 평균"이 수준 변화를 몇 주 늦게 따라가기 때문이며, 학사일정 변수가 필요하다는 05의 제안을 뒷받침한다.
#   단, 종강·개강 날짜는 공식 학사일정으로 확인하지 않았으므로 "무렵"으로 해석한다.

# ──────────────────────────────────────────────────────────────────────
# ## 10. 연구의 한계
#
# 결과를 해석하거나 실제 운영에 쓸 때 고려해야 할 한계를 데이터, 모델·방법, 평가 조건, 운영 적용으로 나눠 적는다.
#
# **데이터**
#
# - **날씨는 예보가 아니라 관측값이다.** 전날 밤에는 예보만 알 수 있으므로, 실제 운영에서는 예보 오차만큼 날씨 효과(비 오는 시간 −27%)가 줄어들 수 있다. 관측소도 부산 1곳(159)뿐이라 지역별 강수 차이를 반영하지 못한다.
# - **행사 정보는 여부와 시작 시간뿐이고 규모(관객 수)가 없다.** 대형 행사의 정점 크기를 맞히지 못하는 가장 큰 원인이다(BTS 공연 날 실제의 25%만 예측).
#   행사표도 완전하지 않아, 학습 기간 급증일 154일 중 93일은 원인을 확인하지 못했다.
# - **학사일정, 관광 성수기, 쇼핑 행사 같은 정보가 없다.** 대학가 역의 개강 오차와 쇼핑·관광지 역의 공휴일 오차가 여기서 나온다.
# - **야구는 경기 예정일 기준이다.** 전날 밤에 우천 취소를 알 수 없기 때문이며(누수 방지), 그 대가로 취소된 날을 많게 예측한다
#   (시험 기간 야구일 MAE: 보정 행사표 F4 131.4 vs 실제 경기만 쓴 원본 F4o 124.4).
#
# **모델·방법**
#
# - **모델 하나가 112개 역을 함께 학습한다.** 역 유형(쇼핑·관광지, 대학가 등)에 따라 공휴일·방학에 반대로 움직이는 패턴을 충분히 구분하지 못한다.
# - **튜닝은 제한된 탐색이다.** XGBoost는 486개 조합 중 10개와 학습 목표 3개만 비교했고, RandomForest는 4개 설정만 비교했다. F4로 고른 설정을 다른 특성 묶음에도 그대로 썼다.
# - **전통 시계열 모델(ARIMA 등)이나 딥러닝(LSTM 등)과는 비교하지 않았다.** 2,688개 시계열(112개 역 × 24시간)마다 따로 만들어야 하고 외부 정보를 넣기 어려워, 대신 계절 기준 규칙 3개를 베이스라인으로 두었다.
# - **호선 변수에 오류가 있었다.** `호선 = 역번호 // 100`으로 만들어, 역번호가 두 자리인 1호선 다대포해수욕장~장림(95~99) 5개 역에 호선 0이 들어갔다
#   (시험 기간 43,800행, 4.46%). 호선만 바로잡아 최종 모델을 다시 학습한 결과 시험 기간 MAE는 26.47명으로, 기존(26.50명)과의 차이가
#   −0.03명(95% 구간 −0.06 ~ +0.01)이었다(`scripts/07_check_line_code.py`, `outputs/tables/07_line_code_check.csv`).
#   역 코드 변수가 이미 각 역을 구분하기 때문이며, 결과와 결론은 바뀌지 않는다. 공유된 결과와 맞추기 위해 코드는 고치지 않았다.
# - **난수 시드 42로 한 번씩만 학습했다.** 시드를 바꿨을 때의 변동은 확인하지 않았으므로, 차이가 매우 작은 비교(RandomForest vs XGBoost 0.24명, 튜닝 전후 0.24명)는 시드에 따라 달라질 수 있다.
#
# **평가 조건**
#
# - **검증 기간이 3개월(여름)이라 결정의 근거가 작다.** 검증 기간의 공휴일은 광복절 하루, 축제일은 13일뿐이다. 검증 기간에서 본 "튜닝 후 공휴일 악화"가 시험 기간(공휴일 25일)에서 나타나지 않은 것이 그 예다.
# - **시험 기간은 1년, 한 번의 평가다.** BTS 공연이나 7일 추석 연휴처럼 그해에만 있던 사건이 결과에 영향을 준다. 다른 해나 다른 도시에서도 같은 결과가 나오는지는 확인하지 않았다.
# - **MAE는 많게 틀린 것과 적게 틀린 것을 같은 비용으로 본다.** 혼잡 대응에서는 적게 예측하는 쪽이 더 위험하므로, 급증 시간대를 얼마나 찾아내는지(재현율) 같은 지표가 추가로 필요하다.
#   MAPE는 실제 100명 이상인 시간대만 계산했다(50·200명 기준에서도 트리 모델이 가장 낫다는 결론은 같음, 03).
# - **일부 구간은 날 수가 적어 신뢰구간이 넓다** (콘서트일 7일, 보정 행사일 12일, 축제일 16일).
#
# **운영 적용**
#
# - **"전날 밤 예측"은 그날의 승차 기록을 당일 밤에 받을 수 있다고 가정한다.** 공개 데이터로는 불가능하고 운영 기관의 내부 자료가 필요하다.
# - **처음 보는 규모의 사건(BTS 공연 등)은 예측하지 못한다.** 행사 규모 정보를 받아 별도로 경보하거나, 새 데이터가 쌓이면 다시 학습해야 한다.
# - 데이터 기간(2026-09) 이후를 예측하려면 새 승차·날씨·행사 자료로 모델을 다시 학습해야 한다.

# ──────────────────────────────────────────────────────────────────────
# ## 최종 정리
#
# | 연구 질문 | 답 (시험 기간 2025-10 ~ 2026-09) |
# | --- | --- |
# | 머신러닝이 단순 규칙보다 나은가 | 그렇다. MAE 39.8 → 26.5명 (−33%). 단, 달력 정보만으로는 규칙보다 나쁘다 |
# | 어떤 정보가 얼마나 도움이 되나 | 과거 승차가 대부분(−19명). 날씨·행사는 전체로는 작지만 비 오는 시간(−27%)·축제일(−21%)에서 크고 확실하다 |
# | 어디서 왜 틀리나 | 대형 행사 규모, 명절 연휴 형태, 쇼핑·관광지 공휴일, 미기록 행사. 대부분 데이터(규모·행사 정보) 문제이고 일부는 모델·실험조건 문제다 |
# | 개선 시도 | 행사표 보정(전체 −0.05명, 보정일 −30명이나 불확실), 행사 종료 후 변수 F5(야구일 −7명, 확실) |
# | 주 모델 | XGBoost. 전체 MAE는 RandomForest와 차이가 불확실하고, 축제일·공휴일·야구일·RMSE에서 낫다 (8절) |
# | 한계 | 날씨 관측값 사용, 행사 규모 정보 없음, 짧은 검증 기간, 한 번의 시험 평가 등 (10절) |

keep = ["역번호", "역명", "날짜", "시", "승차", "쉬는날", "공휴일", "비", "야구", "축제", "콘서트", "야구취소", "행사", "원_행사"]
pt = te[keep].copy()
for k, col in [("E0 베이스라인: 4주 평균", "p_base"), ("E2 XGB·F3 +과거 승차", "p_F3"), ("E3 XGB·F3W +날씨", "p_F3W"),
               ("E4 XGB·F4o +행사(원본)", "p_F4o"), ("E4 XGB·F4 +행사(보정)", "p_F4"), ("개선 XGB·F5 +행사 종료 후", "p_F5"),
               ("E5 RandomForest·F4", "p_rf"), ("E5 Ridge·F4", "p_ridge"), (f"참고 XGB·{FINAL} 튜닝 전 설정", "p_default")]:
    pt[col] = PRED[k].astype("float32")
pt.to_parquet(PROC / "pred_test_06.parquet", index=False)
print(pt.shape)
