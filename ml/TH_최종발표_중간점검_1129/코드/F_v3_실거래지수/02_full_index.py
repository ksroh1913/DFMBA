"""2단계: 전체추정판 지수 (전 기간 자료를 한 번에 써서 추정 → Y(정답)용).
T1  실거래 월세지수: 17개 시도 + 전국(전체 합동) + 서울 강남지역·강북지역
T2  대표단지 지수: 직전 해 거래 상위 K=60, 100개 단지, 동일가중 (17개 시도)
T3  금액가중 대표단지 지수: K=60, 단지 가중 = 직전 해 환산월세 중위 × 거래건수 (17개 시도)
모든 계열: 2021.06 단절 보정 → 2020.01=100 → 원지수 / MA3 / 칼만
출력: work/full.pkl, out/02_단절보정_크기.csv
"""
import os

import pandas as pd

from rentlib import OUT, SIDO, WORK, fix_break, hedonic, kalman, ma3, rep_index, to_index

df = pd.read_pickle(os.path.join(WORK, "rent_clean.pkl"))
df["sido"] = df["sido"].astype(str)
for c in ["apt", "cell"]:
    df[c] = df[c].astype(str)

raw = {"T1": {}, "T2_K60": {}, "T2_K100": {}, "T3_K60v": {}}
for s in SIDO:
    d = df[df["sido"] == s]
    raw["T1"][s] = hedonic(d)
    raw["T2_K60"][s] = rep_index(d, 60)
    raw["T2_K100"][s] = rep_index(d, 100)
    raw["T3_K60v"][s] = rep_index(d, 60, value_weight=True)
    print(s, "완료", flush=True)
raw["T1"]["전국"] = hedonic(df)
seoul = df[df["sido"] == "서울"]
raw["T1"]["강남지역"] = hedonic(seoul[seoul["gangnam"]])
raw["T1"]["강북지역"] = hedonic(seoul[~seoul["gangnam"]])
print("전국·권역 완료", flush=True)

full, jumps = {}, []
for name, regs in raw.items():
    ix, ix_nofix = {}, {}
    for r, logs in regs.items():
        fixed, j = fix_break(logs)
        ix[r] = to_index(fixed)
        ix_nofix[r] = to_index(logs)
        jumps.append({"계열": name, "지역": r, "2021.06 바꾼 크기(%p)": round(j, 2)})
    w = pd.DataFrame(ix).sort_index()
    full[name] = w
    full[name + "_MA3"] = ma3(w)
    full[name + "_KF"] = pd.DataFrame({r: kalman(w[r]) for r in w.columns})
    full[name + "_보정전"] = pd.DataFrame(ix_nofix).sort_index()
pd.to_pickle(full, os.path.join(WORK, "full.pkl"))
jt = pd.DataFrame(jumps).pivot(index="지역", columns="계열", values="2021.06 바꾼 크기(%p)")
jt.to_csv(os.path.join(OUT, "02_단절보정_크기.csv"), encoding="utf-8-sig")
print(jt)
