"""F_v7 12단계 (실행C): 6개월 뒤 대신 3개월·12개월 뒤를 맞히면 성적이 어떻게 되나 (Y = R-ONE 월세, 급등·급락 ±1% 그대로).
모형: R00 중간발표 기준 / R19 기준 + 심리 32개(실거래 X 없음, 주 모형 후보) / S15 최종 + 심리 32개(실거래 X 포함).
12개월 뒤는 입력표에 G12(앞으로 12개월 변화)와 past12가 필요 → 쓰지 않는 열 r3·r6 자리에 넣어 열 순서(12번째부터 설명변수)를 지킴.
앙상블은 ensemble_eval_h.py (H 환경변수, E3 창도 H에 맞춤). 평가: 2021.01~2025.09 (12개월 뒤 정답이 있는 마지막 달) 공통.
"""
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE); M = os.path.dirname(EXP)  # 3_experiments
AN = os.path.join(EXP, "analysis"); OUT = os.path.join(AN, "output"); PY = sys.executable
F6 = os.path.join(M, "06_F_v6_sub_experiments_12-04", "analysis", "output")
SRC = {"R00": os.path.join(OUT, "모형입력표_R00_Y월세RONE_X기준.csv"), "R19": os.path.join(OUT, "모형입력표_R19_Y월세RONE_X기준+심리_32개.csv"),
       "S15": os.path.join(F6, "모형입력표_S15_최종+심리32개.csv")}


def add12(d):
    d = d.copy()
    pp = pd.PeriodIndex(d.결정월, freq="M")
    key = d[["region"]].assign(p=pp)
    lv = key.assign(R=d.R_last.values)
    fut = key.assign(p=pp + 12).merge(lv, on=["region", "p"], how="left").R.values
    pst = key.assign(p=pp - 12).merge(lv, on=["region", "p"], how="left").R.values
    d["r3"] = 100 * (fut / d.R_last.values - 1)
    d["r6"] = 100 * (d.R_last.values / pst - 1)
    return d.rename(columns={"r3": "G12", "r6": "past12"})


for k, p in SRC.items():
    d = pd.read_csv(p, encoding="utf-8-sig")
    d.to_csv(os.path.join(OUT, f"모형입력표_H3_{k}.csv"), index=False, encoding="utf-8-sig")
    add12(d).to_csv(os.path.join(OUT, f"모형입력표_H12_{k}.csv"), index=False, encoding="utf-8-sig")
print("입력표 완료", flush=True)
for h in (3, 12):
    for k in SRC:
        tag = f"H{h}_{k}"
        env = dict(os.environ); env["H"] = str(h); env["THR_UP"], env["THR_DN"] = "1.0", "-1.0"
        t0 = time.time()
        if not os.path.exists(os.path.join(OUT, f"모형결과_10차_{tag}", f"predictions_h{h}.csv")):
            subprocess.run([PY, "-X", "utf8", "-W", "ignore", os.path.join(AN, "rolling_models.py"), "--horizons", str(h), "--windows", "4",
                            "--tag", f"_{tag}", "--values", os.path.join(OUT, f"모형입력표_{tag}.csv")], env=env, check=True, stdout=subprocess.DEVNULL)
        subprocess.run([PY, "-X", "utf8", "-W", "ignore", os.path.join(AN, "ensemble_eval_h.py"), "--tag", f"_{tag}", "--start", "2021-01", "--end", "2025-09"],
                       env=env, check=True, stdout=subprocess.DEVNULL)
        print(f"{tag} 완료 {time.time() - t0:.0f}초", flush=True)
# 6개월 뒤도 같은 평가 기간(2025-09까지)으로 다시 채점
for k, (d, tag) in {"R00": (OUT, "R00_Y월세RONE_X기준"), "R19": (OUT, "R19_Y월세RONE_X기준+심리_32개")}.items():
    env = dict(os.environ); env["H"] = "6"
    subprocess.run([PY, "-X", "utf8", "-W", "ignore", os.path.join(AN, "ensemble_eval_h.py"), "--tag", f"_{tag}", "--start", "2021-01", "--end", "2025-09"], env=env, check=True, stdout=subprocess.DEVNULL)
print("완료")
