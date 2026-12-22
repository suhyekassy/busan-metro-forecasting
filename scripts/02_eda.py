"""02. 탐색적 데이터 분석 (EDA)

notebooks/02_eda.ipynb 와 같은 코드를 실행용 스크립트로 옮긴 것이다 (설명 문단은 주석으로 옮김).
노트북과 같은 결과 파일(outputs/tables, outputs/figures, data/processed)을 만든다.

실행: analysis 폴더에서  python scripts/02_eda.py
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
# # 02. 탐색적 데이터 분석 (EDA)
#
# **목적**: 승차인원이 어떤 패턴으로 움직이는지 확인하고, 모델에 넣을 변수의 근거를 만든다.
# 마지막으로 행사표로 설명되지 않는 급증일을 찾아 원인을 확인하고 데이터를 보강한다.
#
# - 입력: `data/processed/dataset.parquet` (01 전처리 결과)
# - 출력: `outputs/figures/02_*.png`, `outputs/tables/02_*.csv`
# - **원칙**: 분할 기간 그림(1번)을 빼고는 모두 **학습 기간(2024-02 ~ 2025-06)** 데이터만 쓴다.
#   검증·시험 기간을 보고 변수를 정하면 성능이 부풀려지기 때문이다.

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from common import PROC, TAB, SPLITS, C, setup_plot, save_fig

plt = setup_plot()
pd.set_option("display.width", 160)

df = pd.read_parquet(PROC / "dataset.parquet")
tr = df[df["split"] == "train"].copy()
print("전체", df.shape, "/ 학습 기간", tr.shape)

# ──────────────────────────────────────────────────────────────────────
# ## 1. 전체 기간과 분할
#
# 하루 승차 합계의 흐름과 학습·검증·시험 기간을 한 그림에 표시한다.

daily = df.groupby("날짜")["승차"].sum() / 1e4
roll = daily.rolling(7, center=True).mean()

fig, ax = plt.subplots(figsize=(10, 3.6))
ax.plot(daily.index, daily, color=C["grey"], lw=0.6, alpha=0.7, label="일별")
ax.plot(roll.index, roll, color=C["blue"], lw=2, label="7일 평균")
names = {"train": "학습", "val": "검증", "test": "시험"}
for k, (a, b) in SPLITS.items():
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    if k != "train":
        ax.axvspan(a, b, color=C["light"], alpha=0.6, lw=0)
    ax.text(a + (b - a) / 2, daily.max() * 1.02, names[k], ha="center", va="bottom", color=C["ink2"])
ax.set_ylim(0, daily.max() * 1.12)
ax.set_ylabel("하루 승차 (만 명)")
ax.set_title("일별 승차인원과 학습·검증·시험 기간")
ax.legend(loc="lower left", ncol=2)
save_fig(fig, "02_01_split_timeline")
plt.close("all")
print(f"하루 평균 승차: {daily.mean() * 1e4:,.0f}명")

# ──────────────────────────────────────────────────────────────────────
# **읽는 법**: 하루 승차는 평일 90만~100만 명, 주말은 60만~80만 명 사이를 오가며 일주일 단위로 크게 출렁인다.
# 7일 평균이 크게 꺼지는 곳은 설·추석 연휴다. 시험 기간(12개월)에는 2025년 추석·2026년 설이 모두 들어 있다.

# ──────────────────────────────────────────────────────────────────────
# ## 2. 예측 대상(승차인원)의 분포
#
# 한 행 = 한 역·한 시간대의 승차인원이다. 값의 범위와 치우침을 확인한다.

y = tr["승차"]
stats = pd.Series({
    "평균": y.mean(), "표준편차": y.std(), "최솟값": y.min(),
    "25%": y.quantile(.25), "중앙값": y.median(), "75%": y.quantile(.75),
    "95%": y.quantile(.95), "99%": y.quantile(.99), "최댓값": y.max(),
    "0명 비율(%)": (y == 0).mean() * 100, "왜도": y.skew(),
}).round(1)
stats.to_frame("승차 (명/시간대)").to_csv(TAB / "02_target_stats.csv", encoding="utf-8-sig")
show(stats.to_frame("승차 (명/시간대)").T)

st_daily = (tr.groupby(["역명", "날짜"])["승차"].sum().groupby("역명").mean()
              .sort_values(ascending=False))
share10 = st_daily.head(10).sum() / st_daily.sum() * 100

fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.1, 1]})
ax = axes[0]
v = np.log10(1 + y)
ax.hist(v, bins=60, color=C["blue"], edgecolor="white", linewidth=0.3)
ticks = [0, 10, 100, 1000, 10000]
ax.set_xticks(np.log10(1 + np.array(ticks)), [f"{t:,}" for t in ticks])
ax.set_xlabel("시간대별 승차 (명, 로그 눈금)")
ax.set_ylabel("행 수")
ax.set_title("(a) 시간대별 승차 분포")

ax = axes[1]
top = st_daily.head(15)[::-1] / 1e4
ax.barh(top.index, top.values, color=C["blue"], height=0.7)
for i, val in enumerate(top.values):
    ax.text(val + 0.05, i, f"{val:.1f}", va="center", fontsize=8.5, color=C["ink2"])
ax.set_xlabel("하루 평균 승차 (만 명)")
ax.grid(axis="y", visible=False)
ax.grid(axis="x", visible=True)
ax.set_title(f"(b) 승차 상위 15개 역 (상위 10개 역 = 전체의 {share10:.0f}%)")
fig.tight_layout()
save_fig(fig, "02_02_target_distribution")
plt.close("all")

st_daily.rename("하루 평균 승차").round(0).to_csv(TAB / "02_station_daily_mean.csv", encoding="utf-8-sig")
print(f"역 수 {len(st_daily)}, 하루 평균 승차 최대 {st_daily.max():,.0f}명 ({st_daily.idxmax()}), "
      f"최소 {st_daily.min():,.0f}명 ({st_daily.idxmin()})")

# ──────────────────────────────────────────────────────────────────────
# **발견 1. 값의 크기가 역·시간대마다 크게 다르고 한쪽으로 치우쳐 있다.**
#
# - 시간대별 승차의 중앙값은 183명인데 평균은 322명, 최댓값은 9,937명이다 (왜도 2.6). 0명인 행도 13%다.
# - 역별로는 서면이 하루 5.8만 명으로 가장 많고, 가장 적은 역은 175명이다. 상위 10개 역이 전체 승차의 28%를 차지한다.
#
# → **모델링 시사점**: 오차 크기는 큰 역·출퇴근 시간이 좌우한다. 그래서 절대 오차(MAE, RMSE)와 함께 상대 오차(MAPE)를 보고,
# MAPE는 0 근처 값을 피하려고 실제값 100명 이상만 계산한다. 역 규모 차이는 `역코드` 변수와 과거 승차 변수가 흡수한다.

# ──────────────────────────────────────────────────────────────────────
# ## 3. 시간대 패턴: 평일·토요일·일요일/공휴일

daytype = np.select([tr["쉬는날"] == 0, (tr["dow"] == 5) & (tr["공휴일"] == 0)],
                    ["평일", "토요일"], "일요일·공휴일")
prof = tr.groupby([daytype, "시"])["승차"].mean().unstack(0)[["평일", "토요일", "일요일·공휴일"]]

fig, ax = plt.subplots(figsize=(9, 3.8))
for col, colr in zip(prof.columns, [C["blue"], C["orange"], C["aqua"]]):
    ax.plot(prof.index, prof[col], color=colr, label=col, marker="o", ms=3)
for h in [8, 18]:
    val = prof.loc[h, "평일"]
    ax.annotate(f"{val:,.0f}명", (h, val), textcoords="offset points", xytext=(0, 7), ha="center",
                fontsize=9, color=C["ink2"])
ax.set_xticks(range(1, 25, 2), [f"{h}시" for h in range(1, 25, 2)])
ax.set_ylim(0, prof.max().max() * 1.12)
ax.set_ylabel("역·시간대 평균 승차 (명)")
ax.set_title("시간대별 평균 승차: 평일은 출퇴근 두 봉우리, 쉬는 날은 낮 시간 완만한 곡선")
ax.legend(loc="upper left")
save_fig(fig, "02_03_hourly_profile")
plt.close("all")
show(prof.round(0).T)

# ──────────────────────────────────────────────────────────────────────
# **발견 2. 날 유형마다 하루의 모양이 다르다.**
#
# - 평일은 8시(803명)와 18시(794명)에 봉우리가 두 개다. 출퇴근 수요다.
# - 토요일은 오후 4시 무렵 한 번 완만하게 오르고, 일요일·공휴일은 전체적으로 가장 낮다.
#
# → **모델링 시사점**: "몇 시인가"만으로는 부족하고 **"어떤 날의 몇 시인가"**를 함께 알아야 한다.
# 시간대 × 요일 × 공휴일처럼 변수끼리의 조합 효과가 크다는 뜻이다. 이런 조합을 스스로 찾는 트리 모델(XGBoost, RandomForest)이 유리하고,
# 변수를 더하기만 하는 선형 모델(Ridge)은 불리할 것으로 예상한다 (03에서 확인).

# ──────────────────────────────────────────────────────────────────────
# ## 4. 요일·공휴일·계절

d_tot = tr.groupby("날짜").agg(y=("승차", "sum"), dow=("dow", "first"), 공휴일=("공휴일", "max"), 월=("월", "first"))
d_tot["구분"] = np.where(d_tot["공휴일"] == 1, "공휴일",
                       d_tot["dow"].map(dict(enumerate(["월", "화", "수", "목", "금", "토", "일"]))))
order = ["월", "화", "수", "목", "금", "토", "일", "공휴일"]
by_day = d_tot.groupby("구분")["y"].mean().reindex(order) / 1e4
monthly = d_tot["y"].resample("MS").mean() / 1e4

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.3]})
ax = axes[0]
cols = [C["blue"]] * 5 + [C["grey"]] * 3
ax.bar(by_day.index, by_day.values, color=cols, width=0.65)
for i, v_ in enumerate(by_day.values):
    ax.text(i, v_ + 0.8, f"{v_:.0f}", ha="center", fontsize=9, color=C["ink2"])
ax.set_ylabel("하루 승차 (만 명)")
ax.set_title("(a) 요일·공휴일별 하루 승차 (회색 = 쉬는 날)")
ax = axes[1]
ax.plot(monthly.index, monthly.values, color=C["blue"], marker="o", ms=4)
lo = monthly.idxmin()
ax.annotate(f"{lo.year}년 {lo.month}월 {monthly.min():.0f}만 (설 연휴)", (lo, monthly.min()), textcoords="offset points",
            xytext=(10, 0), ha="left", va="center", fontsize=9, color=C["ink2"])
ax.set_ylabel("하루 평균 승차 (만 명)")
ax.set_title("(b) 월별 하루 평균 승차 (학습 기간)")
fig.tight_layout()
save_fig(fig, "02_04_day_month")
plt.close("all")
show(by_day.round(1).to_frame("하루 승차(만 명)").T)

# ──────────────────────────────────────────────────────────────────────
# **발견 3. 공휴일은 평일이어도 일요일 수준으로 떨어진다.**
#
# - 하루 승차: 평일 93만~100만 명(금요일이 가장 많음), 토요일 81만, 일요일 59만, **공휴일 59만**.
# - 월별로는 설 연휴가 있던 2025년 1월이 77만 명으로 가장 낮고, 봄(4~5월)과 가을(11월)이 91만 명 안팎으로 높다.
#
# → **모델링 시사점**: 과거 승차 변수("지난주 같은 요일")만 쓰면 공휴일을 평일처럼 예측하게 된다.
# **공휴일·연휴 전날 변수가 꼭 필요하다.** 계절 차이는 `월` 변수와 최근 4주 평균이 반영한다.

# ──────────────────────────────────────────────────────────────────────
# ## 5. 과거 승차와의 관계: lag 변수의 근거
#
# 각 역의 하루 승차 시계열에서 며칠 전 값과 상관이 높은지(자기상관) 본다.
# 7일 간격으로 높게 나타나면 "지난주 같은 요일" 값이 좋은 예측 단서라는 뜻이다.

piv = tr.groupby(["날짜", "역번호"])["승차"].sum().unstack()
lags = range(1, 36)
acf = pd.Series({k: np.nanmean([piv[c].autocorr(k) for c in piv.columns]) for k in lags})

fig, ax = plt.subplots(figsize=(9, 3.4))
ax.bar(acf.index, acf.values, color=[C["blue"] if k % 7 == 0 else C["grey"] for k in acf.index], width=0.7)
for k in [1, 7, 14, 28]:
    ax.text(k, acf[k] + 0.02, f"{acf[k]:.2f}", ha="center", fontsize=8.5, color=C["ink2"])
ax.axhline(0, color=C["ink2"], lw=0.8)
ax.set_ylim(min(-0.1, acf.min() - 0.08), 1.0)
ax.set_xlabel("며칠 전 (lag)")
ax.set_ylabel("자기상관 (역 평균)")
ax.set_title("역별 하루 승차의 자기상관: 7일 배수에서 높다 (파랑)")
save_fig(fig, "02_05_autocorr")
plt.close("all")

corr = pd.Series({c: tr[["승차", c]].dropna().corr().iloc[0, 1] for c in ["lag_1d", "lag_7d", "mean_4w", "lag_52w"]})
n_ok = pd.Series({c: int(tr[c].notna().sum()) for c in corr.index})
lag_tab = pd.DataFrame({"승차와 상관": corr.round(3), "값 있는 행": n_ok})
lag_tab.to_csv(TAB / "02_lag_corr.csv", encoding="utf-8-sig")
show(lag_tab)

# ──────────────────────────────────────────────────────────────────────
# **발견 4. 승차는 "지난주 같은 요일"과 가장 닮았다.**
#
# - 역별 하루 승차의 자기상관은 7·14·21·28일 전에 약 0.63으로 높고, 1일 전은 0.28로 낮다.
#   어제와 오늘은 평일·주말이 바뀌는 경우가 많아서다.
# - 시간대 단위로 보면 승차와의 상관은 4주 평균 0.972, 7일 전 0.957, 364일 전 0.963, 1일 전 0.917이다.
#
# → **모델링 시사점**: 과거 승차 변수(특히 같은 요일 기준)가 가장 강한 단서다. 베이스라인으로 "최근 4주 같은 요일 평균"을 쓰는 이유이기도 하다.
# 364일 전 값은 상관이 높지만 학습 기간 중 2024년 말 이후에만 값이 있어(49만 행) 쓰임이 제한된다.

# ──────────────────────────────────────────────────────────────────────
# ## 6. 날씨: 비가 오면 승차가 어떻게 바뀌나
#
# 같은 역·같은 시간대·같은 달·같은 날 유형(평일/쉬는 날)의 **비 안 온 시간 평균**과 비교한다.
# 새벽(01~04시, 24시)과 행사일은 뺀다.

d = tr[tr["시"].between(5, 23) & (tr["행사"] == 0)]
keys = ["역번호", "시", "쉬는날", "월"]
base = d[d["강수량"] == 0].groupby(keys)["승차"].mean().rename("base")
r = d[d["강수량"] > 0].join(base, on=keys)
r["강수"] = pd.cut(r["강수량"], [0, 1, 3, 10, 200], labels=["0.1~1mm", "1~3mm", "3~10mm", "10mm 이상"])
r["날"] = np.where(r["쉬는날"] == 0, "평일", "쉬는 날")
eff = (r.groupby(["강수", "날"], observed=True)
         .apply(lambda g: (g["승차"].sum() / g["base"].sum() - 1) * 100, include_groups=False)
         .unstack())[["평일", "쉬는 날"]]
cnt = r.groupby("강수", observed=True)["시"].size() / r["역번호"].nunique()

fig, ax = plt.subplots(figsize=(8, 3.6))
x = np.arange(len(eff))
w = 0.36
for i, (col, colr) in enumerate(zip(eff.columns, [C["blue"], C["orange"]])):
    ax.bar(x + (i - 0.5) * w, eff[col], width=w - 0.03, color=colr, label=col)
    for xi, v_ in zip(x, eff[col]):
        ax.text(xi + (i - 0.5) * w, v_ - 0.3, f"{v_:+.1f}%", ha="center", va="top", fontsize=8.5, color=C["ink2"])
ax.axhline(0, color=C["ink2"], lw=0.8)
ax.set_ylim(eff.min().min() - 4, 1)
ax.set_xticks(x, [f"{b}\n({int(n)}시간)" for b, n in zip(eff.index, cnt.reindex(eff.index))])
ax.tick_params(axis="x", length=0)
ax.set_ylabel("비 안 온 때 대비 승차 변화 (%)")
ax.set_title("시간당 강수량별 승차 변화: 비가 오면 7~12% 줄어든다")
ax.legend(loc="lower left", ncol=2)
save_fig(fig, "02_06_rain_effect")
plt.close("all")
eff.round(1).to_csv(TAB / "02_rain_effect.csv", encoding="utf-8-sig")
show(eff.round(1))

# ──────────────────────────────────────────────────────────────────────
# **발견 5. 비가 오면 승차가 7~12% 줄고, 많이 올수록 더 준다.**
#
# - 평일 기준 약한 비(0.1~1mm) −6.8%, 3~10mm −12.2%. 쉬는 날도 −8~−13%로 비슷하다.
# - 비 오는 시간은 학습 기간 전체의 약 5%뿐이다.
#
# → **모델링 시사점**: 날씨 변수는 **비 오는 시간에 한해** 오차를 줄일 것이다. 전체 평균 오차에는 작게 드러날 수 있으므로,
# 결과는 "비 오는 시간" 구간을 따로 떼어 평가한다. 단, 여기서 쓴 것은 예보가 아닌 관측값이라는 한계가 있다.

# ──────────────────────────────────────────────────────────────────────
# ## 7. 행사: 경기·축제 날 인접역 승차

sj = tr[(tr["역명"] == "사직") & tr["dow"].between(1, 4) & (tr["쉬는날"] == 0)]
game = sj[(sj["야구"] == 1) & (sj["야구취소"] == 0)].groupby("시")["승차"].mean()
nogame = sj[(sj["야구"] == 0) & (sj["행사"] == 0)].groupby("시")["승차"].mean()
n_game = sj[(sj["야구"] == 1) & (sj["야구취소"] == 0)]["날짜"].nunique()

gw = tr[tr["역명"] == "광안"]
fire_day = pd.Timestamp("2024-11-09")
fire = gw[gw["날짜"] == fire_day].set_index("시")["승차"]
sat = gw[(gw["dow"] == 5) & (gw["행사"] == 0) & gw["날짜"].between("2024-10-01", "2024-11-30")].groupby("시")["승차"].mean()

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ax = axes[0]
ax.plot(nogame.index, nogame, color=C["grey"], label="경기 없는 날")
ax.plot(game.index, game, color=C["blue"], label=f"경기일 ({n_game}일)")
pk = game.idxmax()
ax.annotate(f"{pk}시 {game.max():,.0f}명\n(평소 {nogame[pk]:,.0f}명)", (pk, game.max()), textcoords="offset points",
            xytext=(-60, -10), ha="right", fontsize=9, color=C["ink2"])
ax.set_title("(a) 사직역, 화~금 평균 (야간 경기)")
ax.set_ylabel("시간대 평균 승차 (명)")
ax.legend(loc="upper left")
ax = axes[1]
ax.plot(sat.index, sat, color=C["grey"], label="10~11월 다른 토요일")
ax.plot(fire.index, fire, color=C["blue"], label="불꽃축제 (2024-11-09)")
pk = fire.idxmax()
ax.annotate(f"{pk}시 {fire.max():,.0f}명", (pk, fire.max()), textcoords="offset points",
            xytext=(-10, -4), ha="right", fontsize=9, color=C["ink2"])
ax.set_title("(b) 광안역, 부산불꽃축제 날")
ax.legend(loc="upper left")
for ax in axes:
    ax.set_xticks(range(1, 25, 3), [f"{h}시" for h in range(1, 25, 3)])
fig.tight_layout()
save_fig(fig, "02_07_event_effect")
plt.close("all")
print(f"사직역 경기일 하루 승차: {sj[(sj['야구'] == 1) & (sj['야구취소'] == 0)].groupby('날짜')['승차'].sum().mean():,.0f}명 "
      f"vs 비경기일 {sj[(sj['야구'] == 0) & (sj['행사'] == 0)].groupby('날짜')['승차'].sum().mean():,.0f}명")
print(f"광안역 불꽃축제 날 하루 승차: {fire.sum():,.0f}명 vs 다른 토요일 평균 {sat.sum():,.0f}명")

# ──────────────────────────────────────────────────────────────────────
# **발견 6. 행사 효과는 하루 전체가 아니라 "행사가 끝난 직후 몇 시간"에 몰린다.**
#
# - 사직역(화~금 야간 경기): 경기일 하루 승차는 평소보다 50% 많다(11,647명 vs 7,754명). 그런데 늘어난 승차는 거의 다 **경기가 끝난 21~22시**에 몰린다.
#   22시대(22~23시)는 평소 145명인데 경기일에는 2,084명이다. 경기 중인 19~20시대는 평소보다 조금 많은 정도다.
# - 광안역(불꽃축제, 19~20시 진행): 하루 승차가 평소 토요일의 2.9배(37,892명)이고, 축제가 끝난 **20~22시**에 시간당 8,000명 넘게 몰린다.
#
# → **모델링 시사점**: 행사를 "그날 하루 = 1"로만 표시하면 모델은 하루 전체를 조금씩 올리게 된다.
# 행사 시작시간을 이용해 **"행사 종료 직후 시간대"**를 따로 표시하는 변수가 필요할 수 있다 (개선 실험 F5의 근거).

# ──────────────────────────────────────────────────────────────────────
# ## 8. 행사표로 설명되지 않는 급증일
#
# **탐지 규칙** (분석 전에 정하고 바꾸지 않는다)
#
# - 역별 하루 승차가 **같은 요일 직전 4주 중앙값의 1.5배 이상**이고, **3,000명 이상** 많은 날
# - 학습 기간만 본다
#
# 찾은 급증일을 원본 행사표, 공휴일·연휴 전날로 설명되는지 차례로 확인하고,
# 설명되지 않는 날의 원인을 공식 보도로 찾아 행사표를 보정했다 (보정 파일 `events_patch.csv`, 01 전처리 참고).

day = (df.groupby(["역명", "날짜"])
         .agg(y=("승차", "sum"), 원행사=("원_행사", "max"), 행사=("행사", "max"), 공휴일=("공휴일", "max"),
              연휴전날=("연휴전날", "max"), split=("split", "first"))
         .reset_index().sort_values(["역명", "날짜"]))
day["dow"] = day["날짜"].dt.day_of_week
g = day.groupby(["역명", "dow"])["y"]
day["기준"] = pd.concat([g.shift(k) for k in (1, 2, 3, 4)], axis=1).median(axis=1)
day["배율"] = day["y"] / day["기준"]
day["초과"] = day["y"] - day["기준"]

surge = day[(day["split"] == "train") & (day["배율"] >= 1.5) & (day["초과"] >= 3000)].copy()
surge["원인"] = np.select(
    [surge["원행사"] == 1, (surge["공휴일"] == 1) | (surge["연휴전날"] == 1), surge["행사"] == 1],
    ["원본 행사표", "공휴일·연휴 전날", "보정으로 추가한 행사"], "원인 미확인")
summary = surge["원인"].value_counts().reindex(["원본 행사표", "공휴일·연휴 전날", "보정으로 추가한 행사", "원인 미확인"]).fillna(0).astype(int)
summary_tab = pd.DataFrame({"급증일 수": summary})
summary_tab.loc["합계"] = summary.sum()
summary_tab.to_csv(TAB / "02_surge_summary.csv", encoding="utf-8-sig")
print(f"보정 전 설명 안 되는 급증일: {summary['보정으로 추가한 행사'] + summary['원인 미확인']}일 → 보정 후: {summary['원인 미확인']}일")
show(summary_tab)

fig, ax = plt.subplots(figsize=(8, 2.8))
cats = summary.index[::-1]
ax.barh(cats, summary[cats], color=[C["blue"] if c == "보정으로 추가한 행사" else C["grey"] for c in cats], height=0.6)
for i, c in enumerate(cats):
    ax.text(summary[c] + 1, i, f"{summary[c]}일", va="center", fontsize=9, color=C["ink2"])
ax.grid(axis="y", visible=False)
ax.grid(axis="x", visible=True)
ax.set_xlabel("급증일 수 (역·날짜)")
ax.set_title("학습 기간 급증일의 원인")
save_fig(fig, "02_08_surge_causes")
plt.close("all")
show(surge[surge["원인"] == "보정으로 추가한 행사"][["역명", "날짜", "y", "기준", "배율"]].round({"기준": 0, "배율": 2}))

# ──────────────────────────────────────────────────────────────────────
# **원인 미확인 급증일**: 어느 역에, 몇 월에 몰려 있는지 본다.

un = surge[surge["원인"] == "원인 미확인"]
by_st = (un.groupby("역명").agg(일수=("날짜", "size"),
                               주요_월=("날짜", lambda s: ", ".join(f"{m}월" for m in s.dt.month.value_counts().head(3).index)))
           .sort_values("일수", ascending=False))
by_st.to_csv(TAB / "02_surge_unexplained_by_station.csv", encoding="utf-8-sig")
show(by_st.head(12))

top_un = (un.sort_values("초과", ascending=False)
            .assign(요일=lambda d: d["날짜"].dt.day_name().str[:3])
            [["역명", "날짜", "요일", "y", "기준", "배율"]].head(15).round({"기준": 0, "배율": 2}))
top_un.to_csv(TAB / "02_surge_unexplained_top.csv", index=False, encoding="utf-8-sig")
show(top_un)

# ──────────────────────────────────────────────────────────────────────
# **발견 7. 행사표로 설명되지 않는 급증일 중 다수는 행사가 아니라 "달력·계절" 현상이다.**
#
# - 학습 기간 급증일 154일 가운데 원본 행사표로 42일, 공휴일·연휴 전날로 15일이 설명된다. 97일은 원인이 없다.
# - 이 중 원인을 공식 출처로 확인한 것을 보정했다: **지스타(센텀시티역 3일)**, 그리고 우천 취소됐지만 관중이 입장했던 **예정 경기일(사직역 1일)**.
#   설명 안 되는 급증일은 97일 → 93일로 줄었다.
# - 남은 93일은 몇몇 역에 몰려 있다.
#   - **대학가 역의 3월·9월** (동의대 28일, 냉정 7일, 경성대부경대 5일, 체육공원 4일): 방학이 끝나고 개강하는 시기다.
#     "직전 4주"가 방학이라 평소보다 크게 튀어 보인다.
#   - **봄철 주말** (노포 2~4월 19일, 강서구청 3~4월 일요일 7일): 등산·꽃놀이 등 계절 나들이로 추정된다.
#   - **불꽃축제 날 인접역 밖** (2024-11-09 경성대부경대·벡스코): 관람객이 행사표의 인접역보다 넓게 흩어진다.
#   - 원인을 찾지 못한 날 (예: 2025-02-01 부산역·초량).
#
# → **모델링 시사점**
#
# 1. 행사표 보정(지스타, 벡스코역, 경기 예정일 기준)의 효과는 해당 역·날짜에 한정될 것이다. 03에서 **원본 vs 보정 행사표**를 비교한다.
# 2. 대학 개강·봄철 나들이는 몇 주에 걸친 **달라진 평소 수준**이다. "최근 4주 평균"이 몇 주 뒤에야 따라잡으므로 개강 첫 1~2주에 오차가 클 수 있다.
#    2025년 9월 개강은 **검증 기간**에 있으므로, 05 오류 분석에서 검증 기간 오차로 확인한 뒤 학기 변수가 필요한지 판단한다.
# 3. 출처를 찾지 못한 급증일은 넣지 않는다. 보고서에는 "원인 미확인 급증일"로 남긴다.

# ──────────────────────────────────────────────────────────────────────
# ## 정리: EDA 결과와 모델링 연결
#
# | 발견 | 모델링에 반영 |
# | --- | --- |
# | 1. 값이 치우치고 0이 많다 | MAE·RMSE와 함께 MAPE(100명 이상만) 사용 |
# | 2. 날 유형마다 하루 모양이 다르다 (조합 효과) | 트리 모델 사용, 선형 모델(Ridge)과 비교 |
# | 3. 공휴일은 일요일 수준 | 공휴일·쉬는날·연휴 전날 변수 |
# | 4. 지난주 같은 요일과 가장 닮았다 | 과거 승차 변수(lag), 4주 평균 베이스라인 |
# | 5. 비가 오면 7~12% 감소 | 날씨 변수, "비 오는 시간" 구간 평가 |
# | 6. 행사 효과는 종료 직후에 몰린다 | 행사 변수 + 종료 후 변수(F5) |
# | 7. 미기록 행사·개강·계절 급증 | 행사표 보정과 비교 실험, 개강 효과는 검증 기간 오류 분석에서 판단 |
