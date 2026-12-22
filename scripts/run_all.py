"""01 ~ 07 스크립트를 순서대로 모두 실행한다. 하나라도 실패하면 거기서 멈춘다.

실행: analysis 폴더에서  python scripts/run_all.py
걸리는 시간: 약 1시간 (Intel i5-1340P, RAM 16GB 기준. 04 튜닝이 가장 오래 걸린다)
"""
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
STEPS = ["01_preprocess.py", "02_eda.py", "03_modeling.py", "04_tuning.py",
         "05_error_analysis.py", "06_final_eval.py", "07_check_line_code.py"]

start = time.time()
for step in STEPS:
    t0 = time.time()
    print(f"\n========== {step} ==========", flush=True)
    result = subprocess.run([sys.executable, str(HERE / step)], cwd=HERE.parent)
    if result.returncode != 0:
        sys.exit(f"{step} 실행 중 오류로 멈춤 (종료 코드 {result.returncode})")
    print(f"---------- {step} 완료: {(time.time() - t0) / 60:.1f}분", flush=True)
print(f"\n전체 완료: {(time.time() - start) / 60:.1f}분")
