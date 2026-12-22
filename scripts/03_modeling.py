"""03. 모델링: 비교 실험 (검증 기간 평가)

notebooks/03_modeling.ipynb 와 같은 코드를 실행용 스크립트로 옮긴 것이다 (설명 문단은 주석으로 옮김).
노트북과 같은 결과 파일(outputs/tables, outputs/figures, data/processed)을 만든다.

실행: analysis 폴더에서  python scripts/03_modeling.py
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
# # 03. 모델링: 비교 실험 (검증 기간 평가)
#
# **목적**: EDA에서 세운 계획대로 베이스라인, 정보 추가 실험, 모델 비교, 행사표 비교, ablation, 분할 방식 비교를 한다.
#
# - 입력: `data/processed/dataset.parquet`
# - 출력: `outputs/tables/03_*.csv`, `outputs/figures/03_*.png`, `data/processed/pred_val_03.parquet` (05 오류 분석용 예측값)
#
# **평가 원칙**
#
# - 학습: 학습 기간(2024-02 ~ 2025-06). 평가: **검증 기간(2025-07 ~ 09)**.
# - 시험 기간은 이 노트북에서 쓰지 않는다. 설정값 선택(04)과 개선안 결정(05)을 모두 검증 기간으로 한 뒤, 최종 평가(06)에서 한 번만 연다.
# - 모든 모델은 **튜닝 전 기본 설정값**을 쓴다 (`src/modeling.py`). 예측값이 음수면 0으로 자른다.

import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from common import PROC, TAB, FEATURE_SETS, CAL_EXTRA, LAG, WEATHER, EVENT, C, metrics, setup_plot, save_fig
from modeling import fit_predict, evaluate, segment_masks, XGB_PARAMS, RF_PARAMS, RIDGE_ALPHA

plt = setup_plot()
pd.set_option("display.width", 180)

df = pd.read_parquet(PROC / "dataset.parquet")
tr = df[df["split"] == "train"].reset_index(drop=True)
va = df[df["split"] == "val"].reset_index(drop=True)
y_va = va["승차"].to_numpy()
print("학습", tr.shape, "/ 검증", va.shape)
print("XGBoost:", XGB_PARAMS)
print("RandomForest:", RF_PARAMS, "/ Ridge alpha:", RIDGE_ALPHA)

RES, SEG, PRED = {}, {}, {}


def record(name, pred, secs=None):
    m, s = evaluate(y_va, pred, va)
    RES[name], SEG[name], PRED[name] = m, s, pred
    t = f" ({secs:.0f}초)" if secs else ""
    print(f"{name:<28} MAE {m['MAE']:6.1f}  RMSE {m['RMSE']:6.1f}  MAPE {m['MAPE']:5.1f}%{t}")

# ──────────────────────────────────────────────────────────────────────
# ## E0. 베이스라인 (학습 없는 규칙)
#
# | 베이스라인 | 예측값 |
# | --- | --- |
# | 4주 평균 | 지난 4주 같은 요일·같은 시간대 승차의 평균 |
# | 지난주 | 7일 전 같은 시간대 승차 |
# | 작년 같은 날 | 364일 전(같은 요일) 같은 시간대 승차 |

record("E0 베이스라인: 4주 평균", va["mean_4w"].to_numpy())
record("E0 베이스라인: 지난주", va["lag_7d"].to_numpy())
record("E0 베이스라인: 작년 같은 날", va["lag_52w"].to_numpy())

# ──────────────────────────────────────────────────────────────────────
# ## E1~E4. XGBoost에 정보를 하나씩 추가
#
# | 실험 | 특성 묶음 | 더한 정보 |
# | --- | --- | --- |
# | E1 | F1 | 기본 달력 (시간대, 요일, 주말, 역, 호선) |
# | E1 | F2 | + 공휴일, 쉬는날, 월, 연휴 전날 |
# | E2 | F3 | + 과거 승차 (1일·7일 전, 4주 평균, 364일 전) |
# | E3 | F3W | + 날씨 |
# | E4 | F4o | + 행사 (**원본** 행사표) |
# | E4 | F4 | + 행사 (**보정** 행사표) |
# | 개선 | F5 | + 행사 종료 직후 시간대 (EDA 발견 6) |
#
# 학습에 1~2분씩 걸린다.

steps = [("E1 XGB·F1 기본 달력", "F1"), ("E1 XGB·F2 +달력 추가", "F2"), ("E2 XGB·F3 +과거 승차", "F3"),
         ("E3 XGB·F3W +날씨", "F3W"), ("E4 XGB·F4o +행사(원본)", "F4o"), ("E4 XGB·F4 +행사(보정)", "F4"),
         ("개선 XGB·F5 +행사 종료 후", "F5")]
MODELS = {}
for name, fs in steps:
    model, pred, secs = fit_predict("xgb", FEATURE_SETS[fs], tr, va)
    MODELS[fs] = model
    record(name, pred, secs)

# ──────────────────────────────────────────────────────────────────────
# ## E5. 모델 비교 (같은 특성 F4)
#
# | 모델 | 성격 | 기대 |
# | --- | --- | --- |
# | Ridge | 선형 회귀 + L2 정규화. 변수 효과를 **더하기**로만 표현 | 조합 효과(예: 공휴일 × 출근 시간)를 못 잡아 불리 |
# | RandomForest | 깊은 트리 여러 개의 **평균** (배깅). 분산을 줄임 | 조합 효과를 잡음. 드문 급증은 평균에 묻힐 수 있음 |
# | XGBoost | 트리를 차례로 더해 앞 트리의 **오차를 고쳐 나감** (부스팅). 편향을 줄임 | 조합 효과와 드문 패턴 모두 유리 |
#
# Ridge는 범주형 변수를 원-핫 인코딩하고 숫자형을 표준화한다. 이 전처리 기준은 학습 데이터로만 정한다 (파이프라인).

for name, kind in [("E5 Ridge·F4", "ridge"), ("E5 RandomForest·F4", "rf")]:
    model, pred, secs = fit_predict(kind, FEATURE_SETS["F4"], tr, va)
    record(name, pred, secs)
RES_TABLE_ORDER = list(RES)

# ──────────────────────────────────────────────────────────────────────
# ## 결과표: 전체 지표 (검증 기간)

res = pd.DataFrame(RES).T.round(1)
res.index.name = "실험"
res.to_csv(TAB / "03_results_val.csv", encoding="utf-8-sig")
show(res)

order = ["E0 베이스라인: 4주 평균", "E1 XGB·F1 기본 달력", "E1 XGB·F2 +달력 추가", "E2 XGB·F3 +과거 승차",
         "E3 XGB·F3W +날씨", "E4 XGB·F4 +행사(보정)", "개선 XGB·F5 +행사 종료 후"]
labels = ["베이스라인\n(4주 평균)", "F1\n기본 달력", "F2\n+달력 추가", "F3\n+과거 승차", "F3W\n+날씨", "F4\n+행사", "F5\n+종료 후"]
mae = res.loc[order, "MAE"]
base = mae.iloc[0]

fig, ax = plt.subplots(figsize=(9, 3.8))
ax.bar(labels, mae.values, color=[C["grey"]] + [C["blue"]] * (len(order) - 1), width=0.62)
ax.axhline(base, color=C["ink2"], lw=1, ls="--")
ax.text(len(order) - 0.5, base + 0.6, f"베이스라인 {base:.1f}", ha="right", fontsize=9, color=C["ink2"])
for i, v in enumerate(mae.values):
    ax.text(i, v + 0.6, f"{v:.1f}", ha="center", fontsize=9, color=C["ink2"])
ax.set_ylabel("MAE (명)")
ax.set_title("정보를 하나씩 더할 때 검증 기간 MAE")
save_fig(fig, "03_01_stepwise_mae")
plt.close("all")

cmp_names = ["E0 베이스라인: 4주 평균", "E5 Ridge·F4", "E5 RandomForest·F4", "E4 XGB·F4 +행사(보정)"]
cmp_labels = ["베이스라인", "Ridge", "RandomForest", "XGBoost"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for ax, metric in zip(axes, ["MAE", "RMSE"]):
    vals = res.loc[cmp_names, metric]
    ax.bar(cmp_labels, vals.values, color=[C["grey"], C["blue"], C["blue"], C["blue"]], width=0.6)
    for i, v in enumerate(vals.values):
        ax.text(i, v * 1.01 + 0.3, f"{v:.1f}", ha="center", fontsize=9, color=C["ink2"])
    ax.set_title(f"{metric} (명)")
fig.suptitle("모델 비교 (같은 특성 F4, 검증 기간)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
save_fig(fig, "03_02_model_compare")
plt.close("all")

# ──────────────────────────────────────────────────────────────────────
# ## 구간별 MAE (검증 기간)
#
# 전체 평균에 묻히는 효과를 보기 위해 구간을 나눠 본다. 구간 표시는 보정 행사표 기준이다.

seg = pd.DataFrame(SEG).T.round(1)
n_rows = {k: int(m.sum()) for k, m in segment_masks(va).items()}
seg.loc["(행 수)"] = pd.Series(n_rows)
seg.to_csv(TAB / "03_segments_val.csv", encoding="utf-8-sig")
show(seg)

# ──────────────────────────────────────────────────────────────────────
# ### 해석: 정보 추가 실험과 모델 비교 (검증 기간, 기본 설정값)
#
# 1. **첫 번째 실패**: 달력 정보만 준 XGBoost(F1 37.2, F2 36.3)는 단순 규칙인 4주 평균(30.8)보다 나쁘다.
#    역·시간대·요일만 알면 "그 조건의 평균"밖에 낼 수 없고, 그 역의 **최근 수준**을 모르기 때문이다.
# 2. **가장 큰 개선**: 과거 승차를 더하자 MAE가 25.2로, 규칙보다 18% 낮아졌다.
# 3. **날씨는 비 오는 시간에만 도움**: 전체 MAE는 25.2 → 25.4로 오히려 조금 나빠졌지만, 비 오는 시간 MAE는 31.6 → 26.2로 17% 줄었다.
#    비 오는 시간은 검증 기간의 6%뿐이라 전체 평균에 묻히고, 나머지 시간에서는 날씨 변수가 약간의 잡음이 되었다(출퇴근 36.6 → 37.8).
#    튜닝(04)에서 규제를 조정하면 달라지는지 본다.
# 4. **행사 변수: 축제는 개선, 야구는 악화**: 행사를 더하면 축제일 MAE가 204.9 → 173.4로 줄지만, **야구일(사직역)은 148.5 → 161.7로 나빠진다.**
#    보고서 초안에서 본 실패가 검증 기간에서도 똑같이 나타난다. 원인 분석과 개선(F5)은 05에서 다룬다.
# 5. **개선 F5(행사 종료 후)**: 전체 MAE는 24.9 → 25.1로 비슷하지만, 야구일 161.7 → 152.0, 축제일 173.4 → 163.2, 콘서트일 264.0 → 229.2로 행사일이 모두 좋아진다.
# 6. **원본 vs 보정 행사표**: 둘 다 24.9로 같다. 보정 내용(지스타 11월, 해맞이 1월, BOF 6월)이 검증 기간(7~9월)에 거의 없어서 당연한 결과다.
#    보강 효과는 지스타 2025·해맞이 2026이 들어 있는 시험 기간(06)에서 확인한다.
# 7. **모델 비교**
#    - **Ridge(선형)**: MAE 32.4로 규칙보다도 나쁘다. 특히 공휴일 MAE가 106.0(XGBoost 45.0)이다. 변수 효과를 더하기로만 표현하므로 "공휴일이면서 출근 시간"
#      같은 조합을 잡지 못한다. EDA 발견 2의 예상과 같다.
#    - **RandomForest**: MAE 24.8로 XGBoost(24.9)와 같은 수준이지만 RMSE는 64.1로 더 크다. 축제일 MAE가 265.7(XGBoost 173.4)로 크게 나쁘다.
#      여러 트리의 **평균**을 내는 방식이라 드문 급증이 평균에 묻힌다.
#    - **XGBoost**: 앞 트리가 틀린 부분을 다음 트리가 고쳐 나가는 방식이라, 드문 급증까지 따라가 큰 오차(RMSE)가 가장 작다.
#
# 차이가 1명 미만인 비교(예: F3 vs F3W, RF vs XGBoost의 MAE)는 우연일 수 있다. 최종 평가(06)에서 신뢰구간으로 확인한다.

# ──────────────────────────────────────────────────────────────────────
# ## Ablation: 전체 모델(F4)에서 묶음 하나씩 빼기
#
# 정보를 더하는 실험(E1~E4)은 "앞 단계에 무엇을 더하면 좋아지나"를 본다.
# 빼는 실험은 "**다른 정보가 다 있을 때** 이 묶음이 없으면 얼마나 나빠지나"를 본다. 두 결과가 다르면 묶음끼리 정보가 겹친다는 뜻이다.

full = FEATURE_SETS["F4"]
abl = {"전체 (F4)": RES["E4 XGB·F4 +행사(보정)"]}
abl_seg = {"전체 (F4)": SEG["E4 XGB·F4 +행사(보정)"]}
for gname, grp in [("달력 추가 제외", CAL_EXTRA), ("과거 승차 제외", LAG), ("날씨 제외", WEATHER), ("행사 제외", EVENT)]:
    if gname == "행사 제외":   # F4에서 행사를 빼면 F3W와 같다
        abl[gname], abl_seg[gname] = RES["E3 XGB·F3W +날씨"], SEG["E3 XGB·F3W +날씨"]
        print(f"{gname:<10} (F3W 결과 재사용)")
        continue
    cols = [c for c in full if c not in grp]
    _, pred, secs = fit_predict("xgb", cols, tr, va)
    abl[gname], abl_seg[gname] = evaluate(y_va, pred, va)
    print(f"{gname:<10} MAE {abl[gname]['MAE']:.1f} ({secs:.0f}초)")

abl_tab = pd.DataFrame(abl).T[["MAE", "RMSE", "MAPE"]]
abl_tab["MAE 증가"] = abl_tab["MAE"] - abl_tab.loc["전체 (F4)", "MAE"]
abl_tab = abl_tab.round(1)
abl_tab["관련 구간 MAE"] = [
    "", f"공휴일 {abl_seg['달력 추가 제외']['공휴일']:.1f} (전체 모델 {abl_seg['전체 (F4)']['공휴일']:.1f})",
    "", f"비 오는 시간 {abl_seg['날씨 제외']['비 오는 시간']:.1f} (전체 모델 {abl_seg['전체 (F4)']['비 오는 시간']:.1f})",
    f"축제일 {abl_seg['행사 제외']['축제일 (인접역)']:.1f} (전체 모델 {abl_seg['전체 (F4)']['축제일 (인접역)']:.1f})"]
abl_tab.to_csv(TAB / "03_ablation_val.csv", encoding="utf-8-sig")
show(abl_tab)

inc = abl_tab["MAE 증가"].drop("전체 (F4)")
fig, ax = plt.subplots(figsize=(8, 2.8))
ax.barh(inc.index[::-1], inc.values[::-1], color=C["blue"], height=0.55)
for i, v in enumerate(inc.values[::-1]):
    ax.text(v + 0.1, i, f"+{v:.1f}명", va="center", fontsize=9, color=C["ink2"])
ax.grid(axis="y", visible=False)
ax.grid(axis="x", visible=True)
ax.set_xlabel("빼면 늘어나는 MAE (명)")
ax.set_title("Ablation: 전체 모델(F4)에서 묶음을 뺄 때 MAE 증가 (검증 기간)")
save_fig(fig, "03_03_ablation")
plt.close("all")

# ──────────────────────────────────────────────────────────────────────
# ### 해석: ablation
#
# - **과거 승차를 빼면 MAE가 12.4명 늘어난다.** 다른 어떤 묶음보다 크다. 이 모델의 핵심은 과거 승차다.
# - **달력 추가(공휴일 등)를 빼면 2.0명 늘고, 공휴일 MAE는 45.0 → 110.6으로 두 배 넘게 나빠진다.** 과거 승차는 "지난주 같은 요일"을 따라가므로
#   공휴일인지 알려주지 않으면 평일처럼 예측한다 (EDA 발견 3).
# - **날씨(+0.1)와 행사(+0.5)는 전체로는 작지만, 해당 구간에서는 크다.** 날씨를 빼면 비 오는 시간 MAE가 25.5 → 31.2, 행사를 빼면 축제일 MAE가 173.4 → 204.9로 나빠진다.
#   → 이 정보들은 **드물지만 필요한 순간에 결정적**이다. 전체 평균만 보면 효과를 놓친다.

# ──────────────────────────────────────────────────────────────────────
# ## 분할 방식 비교: 무작위 분할 vs 시간 순서 분할
#
# 학습+검증 기간 행을 무작위로 섞어, 같은 크기로 학습·평가 세트를 뽑아 F4를 다시 학습한다.
# 무작위 분할에서는 평가 날짜의 앞뒤 날이 학습에 들어가 있으므로 성능이 부풀려질 것으로 예상한다.

pool = pd.concat([tr, va], ignore_index=True)
rng = np.random.default_rng(42)
idx = rng.permutation(len(pool))
r_tr, r_te = pool.iloc[idx[:len(tr)]], pool.iloc[idx[len(tr):len(tr) + len(va)]]
_, pred_r, secs = fit_predict("xgb", FEATURE_SETS["F4"], r_tr, r_te)
m_rand = metrics(r_te["승차"], pred_r)
m_time = RES["E4 XGB·F4 +행사(보정)"]
split_tab = pd.DataFrame({"시간 순서 분할 (실제 상황)": m_time, "무작위 분할": m_rand}).T.round(1)
split_tab.to_csv(TAB / "03_split_compare.csv", encoding="utf-8-sig")
print(f"무작위 분할은 MAE를 {(1 - m_rand['MAE'] / m_time['MAE']) * 100:.0f}% 낮게(좋게) 보여준다 ({secs:.0f}초)")
show(split_tab)

# ──────────────────────────────────────────────────────────────────────
# ### 해석: 분할 방식
#
# 무작위 분할은 MAE 24.3, RMSE 57.2로 시간 순서 분할(24.9, 60.2)보다 좋게 나온다. 차이는 MAE 3%, RMSE 5%로 크지 않다.
# 과거 승차 변수가 이미 "직전 값"을 담고 있어서 앞뒤 날을 학습에서 본 이득이 일부 겹치기 때문으로 보인다.
# 그래도 실제 운영은 항상 미래를 예측하므로, 이 연구는 시간 순서 분할만 쓴다. 시험 기간에서 차이가 더 커지는지는 06에서 다시 확인한다.

# ──────────────────────────────────────────────────────────────────────
# ## MAPE 기준값 바꿔 보기
#
# MAPE를 "실제 100명 이상"이 아니라 50명, 200명 이상으로 계산해도 결론이 같은지 확인한다.

keys = ["E0 베이스라인: 4주 평균", "E2 XGB·F3 +과거 승차", "E4 XGB·F4 +행사(보정)", "E5 Ridge·F4", "E5 RandomForest·F4"]
mape_tab = pd.DataFrame({k: {f"MAPE (≥{t}명)": metrics(y_va, PRED[k], mape_min=t)["MAPE"] for t in (50, 100, 200)} for k in keys}).T.round(1)
mape_tab.to_csv(TAB / "03_mape_threshold.csv", encoding="utf-8-sig")
show(mape_tab)

# ──────────────────────────────────────────────────────────────────────
# 기준값을 50·100·200명으로 바꿔도 **트리 모델(XGBoost ≈ RandomForest)이 가장 낮다**는 결론은 같다. 다만 베이스라인과 Ridge의 순서는 기준에 따라 바뀐다(50·100명에서는 베이스라인이 낫고, 200명에서는 Ridge 9.1% < 베이스라인 9.3%). MAPE "100명 이상" 기준이 주된 결론을 바꾸지 않는다.

# ──────────────────────────────────────────────────────────────────────
# ## 변수 중요도 (XGBoost F4)
#
# 트리가 나눌 때 그 변수로 오차를 얼마나 줄였는지(gain)의 합이다. 큰 값일수록 예측에 많이 쓰였다.

gain = pd.Series(MODELS["F4"].get_booster().get_score(importance_type="total_gain"))
gain = (gain / gain.sum() * 100).sort_values(ascending=False)
gain.round(2).to_frame("중요도 (%)").to_csv(TAB / "03_feature_importance_F4.csv", encoding="utf-8-sig")
top = gain.head(15)[::-1]
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.barh(top.index, top.values, color=C["blue"], height=0.65)
for i, v in enumerate(top.values):
    ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=8.5, color=C["ink2"])
ax.grid(axis="y", visible=False)
ax.grid(axis="x", visible=True)
ax.set_xlabel("전체 gain 중 비율 (%)")
ax.set_title("XGBoost(F4) 변수 중요도 상위 15개")
save_fig(fig, "03_04_feature_importance")
plt.close("all")

# ──────────────────────────────────────────────────────────────────────
# ### 해석: 변수 중요도
#
# 4주 평균(82%)과 7일 전 승차(13%)가 전체 gain의 95%를 차지한다. 모델은 사실상 **"최근 같은 요일 수준"에서 출발해 공휴일·시간대·날씨·행사로 보정**하는 구조다.
# 행사·날씨 변수의 중요도가 각각 0.3% 이하로 작은 것은 **드물게 켜지기 때문**이다. 켜지는 날에는 효과가 크다는 것을 구간별 MAE와 ablation이 보여준다.
# 중요도는 "평균적으로 얼마나 쓰였나"이지 "필요할 때 얼마나 중요한가"가 아니라는 점에 주의한다.
#
# ## 정리와 다음 단계
#
# | 확인한 것 | 다음 단계 |
# | --- | --- |
# | 과거 승차가 핵심, 달력만으로는 규칙보다 못함 | — |
# | 날씨는 비 오는 시간에만 도움, 다른 시간엔 약간의 잡음 | 04 튜닝에서 규제 조정 |
# | XGBoost ≈ RandomForest (MAE), XGBoost가 큰 오차·행사일에 강함 | 04에서 두 모델 모두 튜닝 후 비교 |
# | 야구 변수가 야구일을 악화, F5가 회복 | 05 오류 분석에서 원인 확인 |
# | 원본·보정 행사표 차이는 검증 기간에서 판단 불가 | 06 시험 기간에서 비교 |

# ──────────────────────────────────────────────────────────────────────
# ## 예측값 저장 (05 오류 분석용)

keep = ["역번호", "역명", "날짜", "시", "승차", "쉬는날", "공휴일", "비", "야구", "축제", "콘서트", "야구취소"]
pv = va[keep].copy()
for k, col in [("E0 베이스라인: 4주 평균", "p_base"), ("E2 XGB·F3 +과거 승차", "p_F3"), ("E3 XGB·F3W +날씨", "p_F3W"),
               ("E4 XGB·F4o +행사(원본)", "p_F4o"), ("E4 XGB·F4 +행사(보정)", "p_F4"), ("개선 XGB·F5 +행사 종료 후", "p_F5"),
               ("E5 Ridge·F4", "p_ridge"), ("E5 RandomForest·F4", "p_rf")]:
    pv[col] = PRED[k].astype("float32")
pv.to_parquet(PROC / "pred_val_03.parquet", index=False)
print(pv.shape)
