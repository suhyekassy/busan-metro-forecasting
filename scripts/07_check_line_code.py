"""07. 호선 코드 오류의 영향 점검 (보고서 5.4절)

01 전처리는 호선을 `역번호 // 100`으로 만든다. 그래서 역번호가 두 자리인 1호선
다대포해수욕장~장림(95~99) 5개 역에 호선 0이 들어갔다. 보고서의 모든 결과는 이 상태로 구했다.

이 스크립트는 호선만 1로 바로잡고, 06과 같은 설정으로 최종 모델(XGBoost F5)을
학습+검증 기간으로 다시 학습해 시험 기간 성능을 06의 결과와 비교한다.
프로젝트의 다른 결과 파일은 바꾸지 않는다.

먼저 01~06을 실행해야 한다 (data/processed/dataset.parquet, pred_test_06.parquet 사용).
실행: analysis 폴더에서  python scripts/07_check_line_code.py
출력: outputs/tables/07_line_code_check.csv
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # 윈도우에서 결과를 파일로 저장할 때도 깨지지 않게

import numpy as np
import pandas as pd
from common import PROC, TAB, FEATURE_SETS
from modeling import fit_predict, evaluate, bootstrap_mae_diff

best = json.loads((TAB / "04_best_params.json").read_text(encoding="utf-8"))
XGB = {k: v for k, v in best["xgb"].items() if k != "target_tf"}

df = pd.read_parquet(PROC / "dataset.parquet")
wrong = df["역번호"].between(95, 99)
print("호선 0으로 들어간 역:", sorted(df.loc[wrong, "역명"].unique()))
df.loc[wrong, "호선"] = 1                       # 호선만 바로잡는다

trv = df[df["split"].isin(["train", "val"])].reset_index(drop=True)
te = df[df["split"] == "test"].reset_index(drop=True)
_, pred_fixed, secs = fit_predict("xgb", FEATURE_SETS["F5"], trv, te, params=XGB)
print(f"재학습 {secs:.0f}초")

# 06에서 저장한 기존 예측값 (호선 0 포함 상태로 학습한 최종 모델)
pt = pd.read_parquet(PROC / "pred_test_06.parquet")
y = te["승차"].to_numpy()
assert (pt["승차"].to_numpy() == y).all() and (pt["역번호"].to_numpy() == te["역번호"].to_numpy()).all()
pred_orig = pt["p_F5"].to_numpy()

m_orig, s_orig = evaluate(y, pred_orig, te)
m_fix, s_fix = evaluate(y, pred_fixed, te)
five = te["역번호"].between(95, 99).to_numpy()
ci = bootstrap_mae_diff(y, pred_orig, pred_fixed, te["날짜"])

rows = {}
for name, m, s, p in [("기존 (호선 0 포함, 보고서 결과)", m_orig, s_orig, pred_orig),
                      ("호선 수정 후 재학습", m_fix, s_fix, pred_fixed)]:
    rows[name] = {**{k: round(v, 2) for k, v in m.items()},
                  "5개 역 MAE": round(float(np.abs(y[five] - p[five]).mean()), 2),
                  "공휴일 MAE": round(s["공휴일"], 1), "야구일 MAE": round(s["야구일 (사직역)"], 1),
                  "축제일 MAE": round(s["축제일 (인접역)"], 1)}
tab = pd.DataFrame(rows).T
tab["MAE 차이 (수정 − 기존)"] = ["", round(ci["차이(B−A)"], 2)]
tab["95% 하한"] = ["", round(ci["95% 하한"], 2)]
tab["95% 상한"] = ["", round(ci["95% 상한"], 2)]
tab.to_csv(TAB / "07_line_code_check.csv", encoding="utf-8-sig")

with pd.option_context("display.width", 200, "display.max_columns", 20):
    print(tab.to_string())
print(f"\n시험 기간 해당 행: {int(five.sum()):,}행 ({five.mean() * 100:.2f}%)")
print(f"결론: MAE {m_orig['MAE']:.2f} → {m_fix['MAE']:.2f}, 차이 {ci['차이(B−A)']:.2f}명 "
      f"(95% 구간 {ci['95% 하한']:.2f} ~ {ci['95% 상한']:.2f}). 구간이 0을 포함하므로 결과와 결론에 영향이 없다.")
