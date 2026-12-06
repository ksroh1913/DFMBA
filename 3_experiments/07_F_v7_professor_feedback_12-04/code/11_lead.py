"""F_v7 11단계: 실거래 지수(원지수·조정 지수)는 R-ONE보다 몇 달 앞서나?
6개월 변화끼리 상관: 실거래 6개월 변화(월 m) vs R-ONE 6개월 변화(월 m + k). k > 0 이면 실거래가 k개월 앞섬.
17개 시도 묶음, 2015.01~2025.12. 이동평균은 평균 내는 만큼 늦어지므로(3개월 평균 ≈ 1개월 늦음) 앞서는 정도가 줄어드는지 본다.
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
M = os.path.dirname(EXP)  # 3_experiments
RES = os.path.join(EXP, "out")
A = pd.read_csv(os.path.join(RES, "01_스무딩지수_로그.csv"), encoding="utf-8-sig", header=[0, 1], index_col=0)
B = pd.read_csv(os.path.join(RES, "10_추가스무딩지수_로그.csv"), encoding="utf-8-sig", header=[0, 1], index_col=0)
S = pd.concat([A, B], axis=1)
S.index = pd.PeriodIndex(S.index, freq="M")
ro = pd.read_csv(os.path.join(M, "data", "processed", "부동산원_가격지수_아파트.csv"), encoding="utf-8-sig")
R = np.log(ro[(ro.통계명 == "월세통합가격지수_아파트") & ro.자치구.isna()].pivot(index="연월", columns="광역지자체", values="값"))
R.index = pd.PeriodIndex(R.index, freq="M")
LAB = {"Y10": "원지수", "Y11": "STL 계절조정", "Y12": "달 평균 계절조정", "Y13": "STL 계절조정 + 3개월 평균", "Y14": "상태공간(추세+계절)",
       "Y20": "원지수 3개월 평균", "Y21": "원지수 6개월 평균", "Y22": "원지수 12개월 평균", "Y23": "STL 계절조정 + 2개월 평균",
       "Y24": "STL 계절조정 + 6개월 평균", "Y25": "STL 계절조정 + 지수평활", "Y26": "STL 계절조정 + HP 필터", "Y27": "STL 계절조정 + 칼만 로컬 레벨"}
rows = []
for k0, lab in LAB.items():
    X = S[k0]
    regs = [c for c in X.columns if c in R.columns]
    dx = (X[regs] - X[regs].shift(6))
    dr = (R[regs] - R[regs].shift(6))
    rec = {"지수": f"{k0} {lab}"}
    for k in range(-2, 9):
        a = dx.loc["2015-01":"2025-12"].stack()
        b = dr.shift(-k).loc["2015-01":"2025-12"].stack()
        j = pd.concat([a, b], axis=1).dropna()
        rec[k] = j.corr().iloc[0, 1]
    best = max(range(-2, 9), key=lambda k: rec[k])
    rec["가장 잘 맞는 선행(개월)"] = best
    rec["그때 상관"] = rec[best]
    rec["동시(0개월) 상관"] = rec[0]
    rows.append(rec)
D = pd.DataFrame(rows)
D.to_csv(os.path.join(RES, "11_선행성.csv"), index=False, encoding="utf-8-sig")
print(D[["지수", "가장 잘 맞는 선행(개월)", "그때 상관", "동시(0개월) 상관"]].round(3).to_string(index=False))
