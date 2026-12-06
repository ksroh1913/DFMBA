"""최종 모델(R19) 한 번에 돌리기: 학습·예측(4년 롤링, 6개월 뒤) → 앙상블·채점(2021.01~2026.02) → 기록된 결과와 비교.

  python 3_run/01_run_final.py            # 전부 (예측 결과가 있으면 학습은 건너뜀)
  python 3_run/01_run_final.py --check    # 학습 없이 비교만

입력: 1_input/model_input_final.csv (경제변수 32개 + 심리 지역차, Y = R-ONE 월세지수 6개월 변화율)
출력: results/model_results_R19/ (RF·ET·XGB·AR 예측), results/ensemble_R19_from202101_to202602/ (앙상블1·2·3 + 채점)
최종 역할: 변화율 = 앙상블3(E3), 급등 = 앙상블1(E1), 급락 = XGB. 사건 = 6개월 뒤 변화율 ±1%.
"""
import os
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
AN = os.path.join(EXP, "2_model")
OUT = os.path.join(EXP, "results")
VALUES = os.path.join(EXP, "1_input", "model_input_final.csv")
TAG, S, E = "_R19", "2021-01", "2026-02"
PY = sys.executable

if "--check" not in sys.argv:
    if not os.path.exists(os.path.join(OUT, "model_results" + TAG, "predictions_h6.csv")):
        subprocess.run([PY, "-X", "utf8", "-W", "ignore", os.path.join(AN, "rolling_models.py"), "--horizons", "6", "--windows", "4",
                        "--tag", TAG, "--values", VALUES], check=True)
    subprocess.run([PY, "-X", "utf8", "-W", "ignore", os.path.join(AN, "ensemble_eval.py"), "--tag", TAG, "--start", S, "--end", E], check=True)

new = pd.read_csv(os.path.join(OUT, f"ensemble{TAG}_from202101_to202602", "summary_h6_W4.csv"), encoding="utf-8-sig")
print(new.to_string(index=False))

# 기록된 결과(최종발표·보고서에 쓴 숫자)와 같은지: 3_run/reference_summary.csv
REF = os.path.join(HERE, "reference_summary.csv")
ref = pd.read_csv(REF, encoding="utf-8-sig")
num = [c for c in new.columns if pd.api.types.is_numeric_dtype(new[c]) and c in ref.columns]
diff = (new[num].reset_index(drop=True) - ref[num].reset_index(drop=True)).abs().max().max()
print(f"\n기록된 결과와 최대 차이: {diff:.6f}  ({'같음' if diff < 1e-6 else '다름 — 패키지 버전 등 확인 필요'})")
