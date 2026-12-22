"""05. 오류 분석과 개선 결정 (검증 기간)

notebooks/05_error_analysis.ipynb 와 같은 코드를 실행용 스크립트로 옮긴 것이다 (설명 문단은 주석으로 옮김).
노트북과 같은 결과 파일(outputs/tables, outputs/figures, data/processed)을 만든다.

실행: analysis 폴더에서  python scripts/05_error_analysis.py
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
# # 05. 오류 분석과 개선 결정 (검증 기간)
#
# **목적**: 튜닝된 모델이 검증 기간에 크게 틀린 곳을 찾고, 원인을 데이터·모델·실험조건으로 나눈 뒤, 개선안을 채택할지 정한다.
# 시험 기간은 여전히 쓰지 않는다. 여기서 정한 최종 모델을 06에서 시험 기간으로 한 번 평가한다.
#
# - 입력: `data/processed/pred_val_04.parquet` (04에서 튜닝된 설정으로 만든 검증 기간 예측값)
# - 출력: `outputs/tables/05_*.csv`, `outputs/figures/05_*.png`, `outputs/tables/05_decision.json`

import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from common import PROC, TAB, C, metrics, setup_plot, save_fig
from modeling import bootstrap_mae_diff

plt = setup_plot()
pd.set_option("display.width", 180)
pv = pd.read_parquet(PROC / "pred_val_04.parquet")
best = json.loads((TAB / "04_best_params.json").read_text(encoding="utf-8"))
y = pv["승차"].to_numpy()
print(pv.shape, "/ 튜닝된 XGBoost:", best["xgb"])

# ──────────────────────────────────────────────────────────────────────
# ## 1. 실패 1: 야구 변수가 야구일 예측을 나쁘게 만든다
#
# 사직역 경기일(취소 제외)의 시간대별 평균 오차(예측 − 실제)를 F3W(행사 정보 없음), F4(행사), F5(행사 + 종료 후)로 비교한다.

g = pv[(pv["역명"] == "사직") & (pv["야구"] == 1) & (pv["야구취소"] == 0)]
n_days = g["날짜"].nunique()
seg_mae = {k: metrics(g["승차"], g[k])["MAE"] for k in ["p_F3W", "p_F4", "p_F5"]}
prof = g.groupby("시")[["승차", "p_F3W", "p_F4", "p_F5"]].mean()
err = prof[["p_F3W", "p_F4", "p_F5"]].sub(prof["승차"], axis=0)
err.columns = ["F3W (행사 없음)", "F4 (+행사)", "F5 (+종료 후)"]
hours = list(range(14, 25))

fig, ax = plt.subplots(figsize=(9.5, 3.8))
w = 0.27
for i, (col, colr) in enumerate(zip(err.columns, [C["grey"], C["orange"], C["blue"]])):
    ax.bar(np.array(hours) + (i - 1) * w, err.loc[hours, col], width=w - 0.02, color=colr, label=col)
ax.axhline(0, color=C["ink2"], lw=0.8)
ax.axvspan(16.5, 23.5, color=C["light"], alpha=0.5, lw=0, zorder=0)
ax.text(16.7, ax.get_ylim()[0] * 0.3, "회색 배경 = '행사저녁' 표시", fontsize=8.5, color=C["ink2"])
ax.set_xticks(hours, [f"{h}시" for h in hours])
ax.set_ylabel("예측 - 실제 (명, 경기일 평균)")
ax.set_title(f"사직역 경기일 시간대별 오차 (검증 기간 {n_days}일): 위 = 과대 예측")
ax.legend(loc="lower left", ncol=3)
save_fig(fig, "05_01_baseball_error")
plt.close("all")
show(pd.DataFrame({"경기일 MAE": seg_mae}).T.round(1))

show(prof.loc[hours].round(0).astype(int).T.rename(index={"승차": "실제", "p_F3W": "F3W", "p_F4": "F4", "p_F5": "F5"}))

# ──────────────────────────────────────────────────────────────────────
# ### 해석: 원인은 "행사저녁" 변수의 설계
#
# - 사직역 경기일 실제 승차는 경기 중인 17~20시대에는 평소 수준(277~441명)이고, **경기가 끝나는 21~22시대에 2,150명, 1,711명으로 몰린다.**
# - F4는 경기일 17~23시를 모두 "행사저녁 = 1"로 받는다. 그래서 저녁 전체를 조금씩 끌어올려 **17~20시는 60~90명 과대 예측**하고,
#   정작 **정점인 21시대는 1,100명, 22시대는 약 800명 과소 예측**한다. 행사 정보가 없던 F3W보다 경기일 MAE가 나빠진다 (146.2 → 148.5).
# - F5는 "시작 +2~+4시간"(20~22시대)을 따로 표시해 예측의 무게를 정점 쪽으로 옮겼다. 경기일 MAE는 136.8로 F3W보다도 낮아졌다.
#   다만 20시대를 과대 예측하는 새 오차가 생겼고(579명 vs 실제 396명), 21시대 정점은 여전히 약 1,000명 부족하다.
#
# **원인 분류**: 데이터(변수 설계 — 행사 시간을 너무 넓게 표현). 정점 크기를 못 맞히는 것은 데이터(관중 규모 정보 없음) 문제로 남는다.

# ──────────────────────────────────────────────────────────────────────
# ## 2. 개선안 F5를 채택할까: 차이의 신뢰구간
#
# 검증 기간 날짜를 1,000번 다시 뽑아(부트스트랩) F5와 F4의 MAE 차이가 우연인지 본다.
# 같은 날의 시간대끼리는 오차가 연관돼 있으므로 **날짜 단위**로 뽑는다.

def seg(name):
    return {"전체": None,
            "야구일 (사직역)": ((pv["역명"] == "사직") & (pv["야구"] == 1)).to_numpy(),
            "축제일 (인접역)": (pv["축제"] == 1).to_numpy(),
            "콘서트일 (인접역)": (pv["콘서트"] == 1).to_numpy()}[name]

rows = {}
for name in ["전체", "야구일 (사직역)", "축제일 (인접역)", "콘서트일 (인접역)"]:
    rows[name] = bootstrap_mae_diff(y, pv["p_F4"], pv["p_F5"], pv["날짜"], mask=seg(name))
ci = pd.DataFrame(rows).T
ci["판정"] = np.where(ci["95% 상한"] < 0, "F5가 확실히 좋음", np.where(ci["95% 하한"] > 0, "F5가 확실히 나쁨", "차이 불확실"))
ci = ci.round({"차이(B−A)": 2, "95% 하한": 2, "95% 상한": 2})
ci.rename(columns={"차이(B−A)": "F5 − F4 MAE (명)"}).to_csv(TAB / "05_F5_vs_F4_ci.csv", encoding="utf-8-sig")
show(ci.rename(columns={"차이(B−A)": "F5 − F4 MAE (명)"}))

# ──────────────────────────────────────────────────────────────────────
# **채택 규칙** (결과를 보기 전에 정함)
#
# F5를 최종 모델로 쓰려면 두 조건을 모두 만족해야 한다.
#
# 1. 전체 MAE가 F4보다 1% 넘게 나빠지지 않는다.
# 2. 행사 구간(야구일·축제일·콘서트일) 중 하나 이상에서 "F5가 확실히 좋음"이다.
#
# 만족하지 않으면 F4를 최종 모델로 쓴다.

f4_mae = metrics(y, pv["p_F4"])["MAE"]
harm_pct = ci.loc["전체", "차이(B−A)"] / f4_mae * 100
event_gain = ci.drop("전체").index[ci.drop("전체")["판정"] == "F5가 확실히 좋음"].tolist()
final = "F5" if (harm_pct < 1.0 and event_gain) else "F4"
decision = {
    "final_features": final,
    "전체 MAE 변화(F5−F4, %)": round(float(harm_pct), 2),
    "F5가 확실히 좋은 행사 구간": event_gain,
    "규칙": "전체 MAE 악화 1% 미만 + 행사 구간 하나 이상에서 95% 구간이 0 미만이면 F5 채택",
    "평가 기간": "검증 기간 (2025-07~09)",
}
(TAB / "05_decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=1), encoding="utf-8")
show(decision)

# ──────────────────────────────────────────────────────────────────────
# ### 결정: F5를 최종 모델로 채택
#
# - 전체 MAE 차이는 +0.02명(95% 구간 −0.03 ~ +0.08)으로 사실상 같다.
# - 야구일 MAE는 10.6명 줄었고(95% 구간 −16.1 ~ −5.1) 우연이라고 보기 어렵다. 콘서트일도 줄었지만 검증 기간에 2일뿐이라 참고만 한다.
# - 축제일은 +4.6명으로 차이가 불확실하다.
#
# 미리 정한 규칙(전체 악화 1% 미만 + 행사 구간 하나 이상 확실한 개선)을 만족하므로 **F5를 최종 모델로 06에서 평가한다.**

# ──────────────────────────────────────────────────────────────────────
# ## 3. 대학가 역의 개강 (EDA 발견 7)
#
# EDA에서 대학가 역의 3월·9월 급증을 확인했다. 2025년 2학기 개강(9월 초)이 검증 기간에 있으므로,
# 대학가 역의 **주별 평균 오차(예측 − 실제)**가 개강 직후에 커지는지 본다.

UNIV = ["동의대", "경성대부경대", "냉정", "체육공원", "부산대"]
pv["주"] = pv["날짜"].dt.to_period("W-SUN").dt.start_time
pv["대학가"] = np.where(pv["역명"].isin(UNIV), "대학가 역 (5곳)", "그 외 역")
day = pv[pv["쉬는날"] == 0]
wk = (day.assign(e=day["p_F5"] - day["승차"])
         .groupby(["주", "대학가"])["e"].mean().unstack())
wk_rel = (day.assign(e=day["p_F5"] - day["승차"]).groupby(["주", "대학가"])
             .apply(lambda d: d["e"].sum() / d["승차"].sum() * 100, include_groups=False).unstack())

fig, ax = plt.subplots(figsize=(9.5, 3.6))
ax.plot(wk_rel.index, wk_rel["그 외 역"], color=C["grey"], marker="o", ms=4, label="그 외 역")
ax.plot(wk_rel.index, wk_rel["대학가 역 (5곳)"], color=C["blue"], marker="o", ms=4, label="대학가 역 (" + ", ".join(UNIV) + ")")
ax.axhline(0, color=C["ink2"], lw=0.8)
ax.axvline(pd.Timestamp("2025-09-01"), color=C["ink2"], lw=0.8, ls="--")
ax.text(pd.Timestamp("2025-09-02"), ax.get_ylim()[0] * 0.9, "9월 첫 주", fontsize=8.5, color=C["ink2"])
ax.set_ylabel("평일 예측 - 실제 (실제 대비 %)")
ax.set_title("주별 예측 편향 (F5, 평일): 0보다 아래 = 실제보다 적게 예측")
ax.legend(loc="lower left")
save_fig(fig, "05_02_univ_bias")
plt.close("all")
wk_rel.round(1).to_csv(TAB / "05_univ_weekly_bias.csv", encoding="utf-8-sig")
show(wk_rel.round(1).T)

# ──────────────────────────────────────────────────────────────────────
# ### 해석: 학기 전환을 몇 주 늦게 따라간다
#
# - **방학 시작(7월 첫째~셋째 주)**: 대학가 역을 6~11% **많게** 예측한다. 과거 승차(지난 4주)가 아직 학기 중 수준이기 때문이다.
# - **개강 직후(9월 첫째 주)**: 반대로 8.7% **적게** 예측한다. 과거 승차가 아직 방학 수준이기 때문이다.
# - 그 외 역은 주별 편향이 ±3.5% 안이다.
#
# **원인 분류**: 데이터(학사일정 정보 없음) + 모델(과거 승차 변수가 수준 변화를 몇 주 늦게 반영).
# **개선안**: "학기 중 / 방학" 변수(대학 학사일정). 대학별·연도별 공식 일정을 모두 확인하지 못해 이번 연구에서는 넣지 않고 **제안으로 남긴다.**

# ──────────────────────────────────────────────────────────────────────
# ## 4. 검증 기간에서 가장 크게 틀린 날 (F5, 역·하루 합계)

dd = (pv.groupby(["역명", "날짜"])
        .agg(실제=("승차", "sum"), F5=("p_F5", "sum"), F4=("p_F4", "sum"), 베이스라인=("p_base", "sum"),
             야구=("야구", "max"), 야구취소=("야구취소", "max"), 축제=("축제", "max"), 콘서트=("콘서트", "max"),
             공휴일=("공휴일", "max"), 비=("비", "max"))
        .reset_index())
dd["오차(F5−실제)"] = dd["F5"] - dd["실제"]
dd["요일"] = dd["날짜"].dt.day_name().str[:3]
tags = []
for _, r in dd.iterrows():
    t = [k for k in ["야구", "축제", "콘서트", "공휴일"] if r[k] == 1]
    if r["야구취소"] == 1: t.append("야구취소")
    if r["역명"] in UNIV and r["날짜"].month == 9: t.append("대학가 9월")
    tags.append(", ".join(t) or "-")
dd["표시"] = tags
worst = dd.reindex(dd["오차(F5−실제)"].abs().sort_values(ascending=False).index).head(15)
worst = worst[["역명", "날짜", "요일", "실제", "F5", "F4", "베이스라인", "오차(F5−실제)", "표시"]].round({"실제": 0, "F5": 0, "F4": 0, "베이스라인": 0, "오차(F5−실제)": 0})
worst.to_csv(TAB / "05_worst_days_val.csv", index=False, encoding="utf-8-sig")
show(worst)

# ──────────────────────────────────────────────────────────────────────
# ### 해석: 검증 기간 큰 오차의 유형
#
# 15건 모두 **실제보다 적게 예측**했다. 드문 급증일에는 모델이 평소 쪽으로 끌려가는(평균으로 회귀하는) 경향이 있다.
#
# | 유형 | 사례 | 원인 분류 |
# | --- | --- | --- |
# | 대형 공연·축제의 규모를 못 맞힘 | 흠뻑쇼 종합운동장 8/15·16 (실제 약 1.5만 명, 예측 0.6만~0.9만), 바다축제 개막 다대포 8/1, 부산국제영화제 센텀시티 9/19·21 | 데이터: 행사 여부만 있고 규모가 없음. 실험조건: 이 규모의 행사가 학습 기간에 드묾 |
# | 여름 공휴일 관광·도심 역 | 광복절(금) 해운대·서면·센텀시티·부산역 | 모델: 공휴일을 역 구분 없이 "일요일처럼" 학습. 여름 관광지 역은 공휴일에 오히려 붐빔 |
# | 행사표에 없는 여름 주말 | 센텀시티 8/2·8/10, 광안 8/2 | 데이터: 기록되지 않은 행사·해수욕장 성수기 |
#
# ## 정리: 05에서 정한 것
#
# | 항목 | 결정 |
# | --- | --- |
# | 최종 모델 | XGBoost (포아송, 튜닝 설정) + **F5** 특성 |
# | 야구일 실패의 원인 | "행사저녁" 변수가 시간대를 너무 넓게 표시 → F5로 일부 개선 |
# | 학기 변수 | 효과는 확인했으나 공식 일정 확보가 어려워 제안으로 남김 |
# | 남은 실패 | 대형 행사 규모, 여름 공휴일 관광지, 미기록 행사 → 06 시험 기간에서 다시 확인 |
