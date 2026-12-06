"""F_v6 2단계: 서브 실험 전부를 팀원 코드(rolling_models·ensemble_eval 사본)로 차례로 실행 (4년 창, 6개월 뒤).
이미 결과가 있으면 건너뜀. Y=실거래 실험은 급등·급락 기준 ±3.3%(팀원 설정)를 환경변수로 넘김.
  python 02_run_all.py            → 전부
  python 02_run_all.py S01 S05    → 이름에 그 글자가 든 것만
"""
import glob
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
AN = os.path.join(EXP, "analysis")
OUT = os.path.join(AN, "output")
PY = sys.executable
only = sys.argv[1:]
tags = sorted(os.path.basename(p)[len("모형입력표_"):-4] for p in glob.glob(os.path.join(glob.escape(OUT), "모형입력표_*.csv"))
              if not p.endswith("_10차_values.csv"))
for tag in tags:
    if only and not any(o in tag for o in only):
        continue
    env = dict(os.environ)
    end = "2026-03"
    if tag.startswith("Y"):
        env["THR_UP"], env["THR_DN"], end = "3.3", "-3.3", "2026-02"
    t0 = time.time()
    if not os.path.exists(os.path.join(OUT, f"모형결과_10차_{tag}", "predictions_h6.csv")):
        subprocess.run([PY, "-X", "utf8", "-W", "ignore", os.path.join(AN, "rolling_models.py"), "--horizons", "6", "--windows", "4",
                        "--tag", f"_{tag}", "--values", os.path.join(OUT, f"모형입력표_{tag}.csv")], env=env, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([PY, "-X", "utf8", "-W", "ignore", os.path.join(AN, "ensemble_eval.py"), "--tag", f"_{tag}", "--start", "2021-01", "--end", end],
                   env=env, check=True, stdout=subprocess.DEVNULL)
    print(f"{tag} 완료 {time.time() - t0:.0f}초", flush=True)
