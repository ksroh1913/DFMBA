"""5단계: 다른 실험이 읽을 정식 자료를 02_데이터\\3_새자료\\실거래월세지수_11-25 에 저장 (+ 만든 코드 사본)."""
import os
import shutil

import pandas as pd

from rentlib import HERE, NEWDATA, OUT, WORK

full = pd.read_pickle(os.path.join(WORK, "full.pkl"))
rt = pd.read_pickle(os.path.join(WORK, "realtime.pkl"))


def long(d):
    parts = []
    for name, w in d.items():
        x = w.stack().rename("값").reset_index()
        x.columns = ["ym", "지역", "값"]
        x.insert(2, "계열", name)
        parts.append(x)
    return pd.concat(parts, ignore_index=True).sort_values(["계열", "지역", "ym"])


keep_full = [k for k in full if not k.endswith("_보정전")] + ["T1_보정전"]
long({k: full[k] for k in keep_full}).to_csv(os.path.join(NEWDATA, "실거래월세지수_전체추정판.csv"), index=False, encoding="utf-8-sig")
long(rt).to_csv(os.path.join(NEWDATA, "실거래월세지수_실시간판.csv"), index=False, encoding="utf-8-sig")
for f in ["04_강남강북_격차.csv", "04_급등급락_기준.csv", "01_시도월별_건수.csv"]:
    shutil.copy2(os.path.join(OUT, f), os.path.join(NEWDATA, f[3:]))
code = os.path.join(NEWDATA, "code")
os.makedirs(code, exist_ok=True)
for f in os.listdir(HERE):
    if f.endswith(".py"):
        shutil.copy2(os.path.join(HERE, f), os.path.join(code, f))
print(sorted(os.listdir(NEWDATA)))
