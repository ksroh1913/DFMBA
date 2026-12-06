"""F_v7 2단계: Y마다 급등·급락 기준을 정하고 팀 코드(rolling_models·ensemble_eval 사본)로 실행 (4년 창, 6개월 뒤).

급등·급락 기준: Y마다 변동 크기가 달라서 고정 ±1%를 쓸 수 없다.
  → 평가 기간(2021.01~2026.02)에 R-ONE 월세(±1%)와 '같은 비율'의 사건이 되도록 Y마다 기준을 정한다.
    (예: R-ONE 급락이 평가 기간 행의 a%면, 그 Y의 G6 하위 a% 값이 급락 기준)
  → 그래서 Y끼리, 그리고 R-ONE과 PR-AUC·F1을 같은 사건 비율로 비교할 수 있다.
  python 02_run_all.py          → 전부 (결과 있으면 건너뜀)
  python 02_run_all.py Y11 M    → 이름에 그 글자가 든 것만
"""
import glob
import json
import os
import subprocess
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
M = os.path.dirname(EXP)  # 3_experiments
AN = os.path.join(EXP, "analysis")
OUT = os.path.join(AN, "output")
PY = sys.executable
S, E = "2021-01", "2026-02"

rone = pd.read_csv(os.path.join(M, "06_F_v6_sub_experiments_12-04", "analysis", "output", "모형입력표_S00_기준_중간발표.csv"), encoding="utf-8-sig")
ev = rone[(rone.결정월 >= S) & (rone.결정월 <= E)].G6.dropna()
p_up, p_dn = float((ev >= 1).mean()), float((ev <= -1).mean())
print(f"R-ONE 평가 기간 사건 비율: 급등 {p_up:.3f}, 급락 {p_dn:.3f}")

only = sys.argv[1:]
tags = sorted(os.path.basename(p)[len("모형입력표_"):-4] for p in glob.glob(os.path.join(glob.escape(OUT), "모형입력표_*.csv")))
thr = {}
for tag in tags:
    d = pd.read_csv(os.path.join(OUT, f"모형입력표_{tag}.csv"), encoding="utf-8-sig")
    g = d[(d.결정월 >= S) & (d.결정월 <= E)].G6.dropna()
    thr[tag] = {"up": round(float(g.quantile(1 - p_up)), 3), "dn": round(float(g.quantile(p_dn)), 3), "n": int(len(g)),
                "G6_sd": round(float(g.std()), 3)}
json.dump({"R-ONE": {"up": 1.0, "dn": -1.0, "p_up": p_up, "p_dn": p_dn}, **thr}, open(os.path.join(EXP, "out", "02_급등급락기준.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
for tag in [t for t in tags if t.startswith("R")] + [t for t in tags if not t.startswith("R")]:
    if only and not any(o in tag for o in only):
        continue
    env = dict(os.environ)
    if tag.startswith("R"):   # R-ONE 월세는 원래 기준 ±1% 그대로
        thr[tag]["up"], thr[tag]["dn"] = 1.0, -1.0
    env["THR_UP"], env["THR_DN"] = str(thr[tag]["up"]), str(thr[tag]["dn"])
    t0 = time.time()
    if not os.path.exists(os.path.join(OUT, f"모형결과_10차_{tag}", "predictions_h6.csv")):
        subprocess.run([PY, "-X", "utf8", "-W", "ignore", os.path.join(AN, "rolling_models.py"), "--horizons", "6", "--windows", "4",
                        "--tag", f"_{tag}", "--values", os.path.join(OUT, f"모형입력표_{tag}.csv")], env=env, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([PY, "-X", "utf8", "-W", "ignore", os.path.join(AN, "ensemble_eval.py"), "--tag", f"_{tag}", "--start", S, "--end", E],
                   env=env, check=True, stdout=subprocess.DEVNULL)
    print(f"{tag} 완료 {time.time() - t0:.0f}초 (기준 {thr[tag]['up']:+.2f} / {thr[tag]['dn']:+.2f})", flush=True)
