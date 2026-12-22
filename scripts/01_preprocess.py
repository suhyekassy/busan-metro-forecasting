"""01. 전처리

notebooks/01_preprocess.ipynb 와 같은 코드를 실행용 스크립트로 옮긴 것이다 (설명 문단은 주석으로 옮김).
노트북과 같은 결과 파일(outputs/tables, outputs/figures, data/processed)을 만든다.

실행: analysis 폴더에서  python scripts/01_preprocess.py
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
# # 01. 전처리
#
# **목적**: 원본 데이터 5종을 점검하고, 모델이 바로 쓸 수 있는 "역 × 날짜 × 시간대" 한 행짜리 표로 만든다.
#
# - 입력: `data/raw/` (승하차, 날씨, 공휴일, 야구 일정, 행사표)
# - 출력: `data/processed/dataset.parquet`, `outputs/tables/01_*.csv`
# - 보고서 연결: 2장 Dataset (출처·구조·품질 점검·전처리·분할)

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from common import RAW, PROC, TAB, split_of

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 160)

# ──────────────────────────────────────────────────────────────────────
# ## 1. 승하차 원본 구조
#
# 부산교통공사 역별·시간대별 승하차 인원. 한 행 = (역, 날짜, 승차 또는 하차), 시간대 24개가 열로 펼쳐진 **넓은 표**다.

raw = pd.read_csv(RAW / "subway" / "subway_20240101_20260930.csv", encoding="utf-8-sig")
hour_cols = [c for c in raw.columns if "시-" in c]

print("크기:", raw.shape)
print("기간:", raw["년월일"].min(), "~", raw["년월일"].max(), f"({raw['년월일'].nunique()}일)")
print("역번호:", raw["역번호"].nunique(), "/ 역명:", raw["역명"].nunique())
print("구분:", raw["구분"].unique().tolist())
print("시간대 열:", hour_cols[0], "...", hour_cols[-1], f"({len(hour_cols)}개)")
show(raw.head(3))

# ──────────────────────────────────────────────────────────────────────
# 역번호(112)가 역명(108)보다 많은 이유: 환승역은 호선마다 역번호가 따로 있다. 역번호 앞자리가 호선이다.
#
# **주의 (호선 변수)**: 7절의 `호선 = 역번호 // 100`은 역번호가 두 자리인 1호선 다대포해수욕장~장림(95~99) 5개 역에 호선 0을 준다.
# 이 오류는 결과를 공유한 뒤 발견했다. 호선만 바로잡아 최종 모델을 다시 학습해도 결과가 바뀌지 않음을 확인했으므로
# (`scripts/07_check_line_code.py`, 06 노트북 10절), 보고서의 숫자와 맞추기 위해 코드는 그대로 둔다.

names = raw.groupby("역명")["역번호"].unique()
show(names[names.str.len() > 1])

# ──────────────────────────────────────────────────────────────────────
# ## 2. 품질 점검
#
# 결측, 합계 불일치, 음수, 중복, 역별 기록 일수를 확인한다.

key = ["역번호", "년월일", "구분"]
dup_mask = raw.duplicated(key, keep=False)
days_per_station = raw.groupby(["역번호", "구분"])["년월일"].nunique()

checks = pd.DataFrame([
    ("빈 셀 수", int(raw.isna().sum().sum())),
    ("시간대 합 ≠ 합계 열인 행", int((raw[hour_cols].sum(axis=1) != raw["합계"]).sum())),
    ("음수 값 셀", int((raw[hour_cols] < 0).sum().sum())),
    ("(역번호, 날짜, 구분) 중복 행", int(dup_mask.sum())),
    ("역별 기록 일수 최소", int(days_per_station.min())),
    ("역별 기록 일수 최대", int(days_per_station.max())),
], columns=["점검 항목", "값"])
show(checks)

show(raw.loc[dup_mask, key + ["역명", "합계"]])

# ──────────────────────────────────────────────────────────────────────
# **중복 2쌍**: 같은 역·날짜·구분이 두 번 기록돼 있고, 한쪽은 합계 26명짜리 부분 기록이다.
# → **합계가 큰 정상 행만 남긴다.** (평균을 내면 실제의 절반 정도 값이 되어 학습 데이터를 오염시킨다.)

before = len(raw)
raw = raw.sort_values("합계").drop_duplicates(key, keep="last").sort_index()
print(f"{before} → {len(raw)}행 (제거 {before - len(raw)})")
checks.loc[len(checks)] = ("중복 처리 후 제거된 행", before - len(raw))
checks.to_csv(TAB / "01_quality_checks.csv", index=False, encoding="utf-8-sig")

# ──────────────────────────────────────────────────────────────────────
# ## 3. 긴 표로 변환
#
# "역 × 날짜 × 시간대" 한 행에 승차·하차가 열로 들어가는 형태로 바꾼다.
#
# - 시간대 `01시-02시` → `시 = 1`, …, `24시-01시` → `시 = 24` (자정~01시, 운행일 기준 마지막 시간대)

long = raw.melt(id_vars=["역번호", "역명", "년월일", "구분"], value_vars=hour_cols,
                var_name="시간대", value_name="인원")
long["시"] = long["시간대"].str[:2].astype("int8")
long["날짜"] = pd.to_datetime(long["년월일"])

df = (long.set_index(["역번호", "역명", "날짜", "시", "구분"])["인원"]
          .unstack("구분").reset_index())
df.columns.name = None
df = df.sort_values(["역번호", "날짜", "시"]).reset_index(drop=True)

expected = raw["역번호"].nunique() * raw["년월일"].nunique() * 24
print(df.shape, "| 기대 행 수:", expected, "| 일치:", len(df) == expected)
show(df.head())

zero_share = (df["승차"] == 0).groupby(df["시"]).mean().mul(100).round(1)
print(f"승차 0명인 행 비율: 전체 {(df['승차'] == 0).mean() * 100:.1f}%")
show(zero_share.to_frame("승차 0명 비율(%)").T)

# ──────────────────────────────────────────────────────────────────────
# 새벽(01~04시)은 운행이 거의 없어 대부분 0이다. 0이 많은 시간대는 백분율 오차(MAPE)를 폭주시키므로, **MAPE는 실제값 100명 이상인 시간대만 계산한다** (03 노트북).

# ──────────────────────────────────────────────────────────────────────
# ## 4. 공휴일

hol = pd.read_csv(RAW / "holiday" / "holidays_20240101_20261231.csv", encoding="utf-8-sig")
hol["날짜"] = pd.to_datetime(hol["날짜"].astype(str))
print(len(hol), "일")
hol_set = set(hol["날짜"])
show(hol.head())

# ──────────────────────────────────────────────────────────────────────
# ## 5. 날씨 (기상청 부산 관측소 159, 시간별)
#
# - 강수량 빈칸 = 비가 오지 않은 시간(기상청 표기 관례) → 0
# - 기온 빈칸 → 직전 시간 값
# - 날씨가 없는 시간대는 빈칸으로 둔다 (XGBoost는 빈칸을 스스로 처리)

w = pd.read_csv(RAW / "weather" / "weather_20240101_20260930.csv", encoding="utf-8-sig",
                usecols=["tm", "ta", "rn"])
w["tm"] = pd.to_datetime(w["tm"])
w = w.drop_duplicates("tm").set_index("tm").sort_index()

full = pd.date_range(w.index.min(), w.index.max(), freq="h")
print("관측 시간:", len(w), "/ 전체 시간:", len(full), "/ 빠진 시간:", len(full.difference(w.index)))
print("강수량 빈칸:", int(w["rn"].isna().sum()), "/ 기온 빈칸:", int(w["ta"].isna().sum()))

w["강수량"] = w["rn"].fillna(0)
w["기온"] = w["ta"].ffill()
w["비"] = (w["강수량"] > 0).astype("int8")
w["강수_3h"] = w["강수량"].rolling(3, min_periods=1).sum()
print("비 온 시간:", int(w["비"].sum()))

# ──────────────────────────────────────────────────────────────────────
# ## 6. 행사표 점검
#
# 행사표 274건: 야구 209, 축제 47, 콘서트 15, 기타 3. 각 행에 출처 URL과 검증 상태가 있다.

ev = pd.read_csv(RAW / "events" / "events_v2.csv", encoding="utf-8-sig")
ev["날짜"] = pd.to_datetime(ev["날짜"])
show(pd.crosstab(ev["분류"], ev["검증"], margins=True))

# ──────────────────────────────────────────────────────────────────────
# **야구 경기 수 대조**: KBO 일정 파일은 234경기인데 행사표는 209건이다.

kbo = pd.read_csv(RAW / "kbo" / "kbo_lotte_home_20240101_20261010.csv", encoding="utf-8-sig")
kbo["날짜"] = pd.to_datetime(kbo["날짜"])
played = kbo[kbo["결과"] != "취소"]
ev_kbo_days = set(ev.loc[ev["분류"] == "KBO홈경기", "날짜"])

print("일정 전체:", len(kbo), "/ 취소:", int((kbo["결과"] == "취소").sum()), "/ 치른 경기:", len(played))
print("치른 경기의 날짜 수(하루 2경기 합침):", played["날짜"].nunique())
print("행사표 야구 날짜 수:", len(ev_kbo_days), "/ 날짜가 정확히 일치:", set(played["날짜"]) == ev_kbo_days)

# ──────────────────────────────────────────────────────────────────────
# → 234경기 − 취소 22 = 212경기, 하루 2경기를 합치면 **209일**로 행사표와 정확히 일치한다.
#
# **출처 없는 행 처리**: `검증 = 데이터확인`인 3건(새해 해맞이)은 출처 URL 없이 승차 급증을 보고 추가된 행이다.
# 출처 불명확 데이터는 쓰지 않으므로 원본에서는 **제외한다.** (공식 보도로 확인된 해맞이는 아래 보정 파일로 다시 넣는다.)

ev_orig = ev[ev["검증"] == "확인"].copy()
print("원본에서 제외:", ev.loc[ev["검증"] != "확인", ["날짜", "행사명"]].to_string(index=False))
print("원본 사용 행:", len(ev_orig))

# ──────────────────────────────────────────────────────────────────────
# ## 6-1. 행사표 보정 (`events_patch.csv`)
#
# 행사표의 각 날짜를 공식 보도·기관 발표와 대조하고, 승차 데이터의 급증일과 맞춰 보았다 (상세는 02 EDA).
# 그 결과를 원본은 그대로 둔 채 **별도 보정 파일**로 관리한다.
#
# | 보정 | 내용 | 근거 |
# | --- | --- | --- |
# | 추가 | 지스타 2024·2025 (벡스코, 4일씩) | 학습 기간 센텀시티·벡스코역 급증의 원인. 언론 보도 |
# | 추가 | 새해 해맞이 2024~2026 (해운대·광안) | 공식 보도 (2025년은 연례 고정 행사로 표시) |
# | 인접역 추가 | 2025 BOF 콘서트에 벡스코역 | 공연장이 벡스코. 부산시 보도자료 |
# | 정의 변경 | 야구 = **경기 예정일** (취소 포함) | 전날 밤에는 취소 여부를 알 수 없다. 실제 치른 경기만 쓰면 미래 정보 누수 |

patch = pd.read_csv(RAW / "events" / "events_patch.csv", encoding="utf-8-sig")
patch["날짜"] = pd.to_datetime(patch["날짜"])
PATCH_INCLUDE = {"공식확인", "연례행사"}   # 개별 출처가 있는 것만 쓰려면 {"공식확인"}
patch_use = patch[patch["검증"].isin(PATCH_INCLUDE)]
print("보정 행:", len(patch), "/ 사용:", len(patch_use))
show(patch[["날짜", "행사명", "인접역", "검증", "보정유형"]])

# 야구: KBO 일정 파일의 모든 예정 경기 (취소 포함). 장소는 모두 사직.
kbo_rows = kbo.assign(행사명="KBO 롯데 홈경기", 인접역="사직", 분류="KBO홈경기")[["날짜", "시작시간", "행사명", "인접역", "분류"]]
played_day = kbo.groupby("날짜")["결과"].apply(lambda s: (s != "취소").any())
cancel_days = set(played_day[~played_day].index)      # 그날 예정 경기가 모두 취소된 날
print("경기 예정일:", kbo["날짜"].nunique(), "/ 전부 취소된 날:", len(cancel_days))

ev_new = pd.concat([ev_orig[ev_orig["분류"] != "KBO홈경기"], patch_use, kbo_rows], ignore_index=True)


def event_rows(table):
    # 행사표 → (역명, 날짜, 종류, 시작시) 한 줄씩. 인접역이 여러 개면 역마다 한 줄.
    t = table.copy()
    t["종류"] = t["분류"].map({"KBO홈경기": "야구", "콘서트": "콘서트"}).fillna("축제")   # 전시·행사도 '축제' 묶음
    t["시작시"] = pd.to_numeric(t["시작시간"].astype(str).str[:2], errors="coerce")
    t["역명"] = t["인접역"].str.split(",")
    t = t.explode("역명")
    t["역명"] = t["역명"].str.strip()
    return t[["역명", "날짜", "종류", "시작시", "행사명"]]


rows_orig, rows_new = event_rows(ev_orig), event_rows(ev_new)
unknown = (set(rows_orig["역명"]) | set(rows_new["역명"])) - set(df["역명"])
print("승하차 데이터에 없는 인접역 이름:", unknown or "없음")
show(rows_new.groupby("종류")["역명"].unique())

# ──────────────────────────────────────────────────────────────────────
# ## 7. 변수 만들기
#
# | 묶음 | 변수 | 설명 |
# | --- | --- | --- |
# | 달력 | 시, dow, 주말, 역코드, 호선, 공휴일, 쉬는날, 월, 연휴전날 | 날짜에서 계산 |
# | 과거 승차 | lag_1d, lag_7d, mean_4w, lag_52w | 같은 역·같은 시간대의 1일·7일·4주 평균·364일 전 승차 |
# | 날씨 | 기온, 강수량, 비, 강수_3h | 해당 시간대 시작 시각의 관측값 |
# | 행사 | 야구, 축제, 콘서트, 행사저녁, 행사_7일전 | 행사장 인접역에만 1 (보정 행사표 기준) |
# | 행사 종료 후 | 야구후, 콘서트후, 축제후 | 시작 +2~+4시간 시간대만 1 (개선 시도) |
# | 행사 (원본) | 원_야구, 원_축제, … | 보정 전 원본 행사표 기준. "보강 전 vs 후" 비교 실험용 |
# | 분석용 | 야구취소 | 예정 경기가 모두 취소된 날. 모델 입력으로 쓰지 않는다 |

# 달력
df["dow"] = df["날짜"].dt.day_of_week.astype("int8")          # 월=0 … 일=6
df["주말"] = (df["dow"] >= 5).astype("int8")
df["공휴일"] = df["날짜"].isin(hol_set).astype("int8")
df["쉬는날"] = ((df["주말"] == 1) | (df["공휴일"] == 1)).astype("int8")
df["월"] = df["날짜"].dt.month.astype("int8")
df["연휴전날"] = (df["날짜"] + pd.Timedelta(days=1)).isin(hol_set).astype("int8")
df["역코드"] = df["역번호"].astype("category").cat.codes.astype("int16")
df["호선"] = (df["역번호"] // 100).astype("int8")

# 과거 승차: 같은 역·같은 시간대 안에서 날짜순으로 "과거 방향"으로만 민다 (누수 방지)
g = df.groupby(["역번호", "시"])["승차"]
df["lag_1d"] = g.shift(1)
df["lag_7d"] = g.shift(7)
df["mean_4w"] = (g.shift(7) + g.shift(14) + g.shift(21) + g.shift(28)) / 4
df["lag_52w"] = g.shift(364)

# 날씨: 시간대 시작 시각 = 날짜 + 시 (24시 = 다음 날 00시)
ts = df["날짜"] + pd.to_timedelta(df["시"].astype(int), unit="h")
wj = w.reindex(ts.values)
for c in ["기온", "강수량", "비", "강수_3h"]:
    df[c] = wj[c].to_numpy()
miss = df["기온"].isna()
print("날씨 빈칸 행:", int(miss.sum()))
print("빈칸 위치:", df.loc[miss, ["날짜", "시"]].drop_duplicates().to_string(index=False))
print("→ 마지막 날 24시(= 2026-10-01 00시)는 날씨 관측 범위 밖이다. 시험 기간 마지막 1시간이라 영향은 무시할 수준.")

KINDS = ["야구", "콘서트", "축제"]


def add_event_flags(df, rows, prefix=""):
    # 행사 표시 변수들을 만든다. prefix="원_"이면 원본 행사표 버전.
    day = (rows.assign(v=1).pivot_table(index=["역명", "날짜"], columns="종류", values="v", aggfunc="max")
               .reindex(columns=KINDS).add_prefix(prefix).reset_index())
    df = df.merge(day, on=["역명", "날짜"], how="left")

    # 행사 종료 후: 시작시간 +2 ~ +4 시간대 (시작시간이 있는 행사만)
    post = (rows.dropna(subset=["시작시"])
                .assign(시=lambda d: d["시작시"].astype(int).map(lambda s: list(range(s + 2, s + 5))))
                .explode("시"))
    post["시"] = post["시"].astype("int8")
    post = (post.assign(v=1).pivot_table(index=["역명", "날짜", "시"], columns="종류", values="v", aggfunc="max")
                .reindex(columns=KINDS).add_suffix("후").add_prefix(prefix).reset_index())
    df = df.merge(post, on=["역명", "날짜", "시"], how="left")

    cols = [prefix + k for k in KINDS] + [prefix + k + "후" for k in KINDS]
    df[cols] = df[cols].fillna(0).astype("int8")
    p = prefix
    df[p + "행사"] = ((df[p + "야구"] + df[p + "콘서트"] + df[p + "축제"]) > 0).astype("int8")
    df[p + "행사저녁"] = (((df[p + "야구"] + df[p + "콘서트"]) > 0) & df["시"].between(17, 23)).astype("int8")
    df = df.sort_values(["역번호", "날짜", "시"]).reset_index(drop=True)
    df[p + "행사_7일전"] = df.groupby(["역번호", "시"])[p + "행사"].shift(7).fillna(0).astype("int8")
    return df


df = add_event_flags(df, rows_new)              # 보정 행사표 (주 실험)
df = add_event_flags(df, rows_orig, "원_")      # 원본 행사표 (비교 실험)
df["야구취소"] = ((df["역명"] == "사직") & df["날짜"].isin(cancel_days)).astype("int8")

flag_cols = ["야구", "콘서트", "축제", "행사저녁", "야구후", "콘서트후", "축제후"]
show(pd.DataFrame({"원본": [int(df["원_" + c].sum()) for c in flag_cols],
              "보정": [int(df[c].sum()) for c in flag_cols]}, index=flag_cols).T.rename_axis("1인 행 수"))

# ──────────────────────────────────────────────────────────────────────
# ## 8. 분할과 저장
#
# 시간 순서로 나눈다. 2024년 1월은 "지난 4주 평균"을 계산할 과거가 없어 쓰지 않는다.
#
# | 구분 | 기간 | 쓰임 |
# | --- | --- | --- |
# | train | 2024-02 ~ 2025-06 | 학습 |
# | validation | 2025-07 ~ 2025-09 | 튜닝·모델 선택 |
# | test | 2025-10 ~ 2026-09 | 최종 평가 (12개월: 명절·불꽃축제·야구 시즌 포함) |

df["split"] = split_of(df["날짜"])
assert df.loc[df["split"] != "none", "mean_4w"].notna().all(), "분할 구간에 4주 평균 빈칸이 있으면 안 된다"

split_tab = (df[df["split"] != "none"].groupby("split", sort=False)
               .agg(시작=("날짜", "min"), 끝=("날짜", "max"), 행수=("승차", "size"), 평균승차=("승차", "mean")))
split_tab["평균승차"] = split_tab["평균승차"].round(1)
split_tab["시작"] = split_tab["시작"].dt.date
split_tab["끝"] = split_tab["끝"].dt.date
split_tab.to_csv(TAB / "01_split_summary.csv", encoding="utf-8-sig")
show(split_tab)

for c in ["lag_1d", "lag_7d", "mean_4w", "lag_52w", "기온", "강수량", "강수_3h", "승차", "하차"]:
    df[c] = df[c].astype("float32")

df.to_parquet(PROC / "dataset.parquet", index=False)
print("저장: data/processed/dataset.parquet", df.shape, f"{df.memory_usage(deep=True).sum() / 1e9:.2f} GB(메모리)")

summary = pd.DataFrame([
    ("부산교통공사 역별 시간대별 승하차", "2024-01-01 ~ 2026-09-30", f"{len(raw):,}행 (중복 제거 후), 역번호 {raw['역번호'].nunique()}개", "예측 대상, 과거 승차 변수"),
    ("기상청 부산 관측소(159) 시간별 관측", "같은 기간", f"{len(w):,}시간, 비 온 시간 {int(w['비'].sum()):,}", "날씨 변수"),
    ("공휴일", "2024 ~ 2026", f"{len(hol)}일", "달력 변수"),
    ("행사표 (출처 확인된 행, 야구 제외)", "2024 ~ 2026", f"원본 {int((ev_orig['분류'] != 'KBO홈경기').sum())}행 + 보정 {len(patch_use)}행", "행사 변수"),
    ("롯데 홈경기 일정 (KBO)", "2024 ~ 2026", f"{len(kbo)}경기 (취소 {int((kbo['결과']=='취소').sum())}), 예정일 {kbo['날짜'].nunique()}일", "야구 변수 (예정 기준)"),
], columns=["데이터", "기간", "규모", "쓰임"])
summary.to_csv(TAB / "01_dataset_summary.csv", index=False, encoding="utf-8-sig")
show(summary)

# ──────────────────────────────────────────────────────────────────────
# ## 정리
#
# - 중복 2쌍을 정상 행으로 정리했고, 그 외 결측·합계 불일치·음수는 없다.
# - 야구 일정과 행사표는 날짜가 정확히 일치한다. 출처 없는 행 3건은 원본에서 제외했다.
# - 행사표는 공식 출처로 확인한 보정(지스타·해맞이 추가, 벡스코역 추가)을 별도 파일로 반영했고, 야구는 경기 예정일 기준으로 표시했다.
# - 원본 행사표 기준 변수(`원_` 접두어)도 함께 저장해 보강 효과를 비교할 수 있게 했다.
# - 결과: `dataset.parquet` (역 × 날짜 × 시간대, 변수 포함). 다음 단계는 `02_eda.ipynb`.
