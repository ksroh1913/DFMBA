# -*- coding: utf-8 -*-
"""
[절제·강건성 비교용] 실거래 헤도닉 지수(v2, 갱신 포함, 셀가중+입주더미)로 학습 데이터 두 벌을 만든다.

  모형입력표_10차_values_rtmsT.csv  타깃 교체: G6·past1·past3·past6·R_last 를 실거래 지수로 (설명변수 47열 동일).
                                    G6 는 2015-07 이후만(부동산원 타깃과 평가 기간을 맞추기 위해 그 전은 NaN)
  모형입력표_10차_values_rtmsin.csv 입력 추가: 부동산원 타깃은 그대로, 실거래 지수의 t−1 기준 1·3·6개월 변화율 3열 추가
규칙은 10차와 동일: 결정월 t 에 알 수 있는 지수는 t−1 월까지. G6_t = 100·(I_{t+5}/I_{t−1} − 1), past_k = 100·(I_{t−1}/I_{t−1−k} − 1)
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import ANALYSIS_OUTPUT_DIR as A
V3 = "--v3" in sys.argv
SUF = "_v3" if V3 else ""
IDXDIR, COL = ("실거래월세지수_v3", "지수_주") if V3 else ("실거래월세지수_v2", "지수_셀가중_입주더미")
v = pd.read_csv(os.path.join(A, "모형입력표_10차_values.csv"), encoding="utf-8-sig")
r = pd.read_csv(os.path.join(A, IDXDIR, "실거래월세지수_17시도.csv"), encoding="utf-8-sig")
I = r.pivot_table(index="연월", columns="광역지자체", values=COL).sort_index()
months = pd.period_range(I.index.min(), "2027-12", freq="M").strftime("%Y-%m")
I = I.reindex(months)
def feat(region, t):
    s = I[region]; i = list(s.index).index(t)
    f = lambda a, b: 100 * (s.iloc[a] / s.iloc[b] - 1) if a < len(s) and b >= 0 else np.nan
    return dict(G6=f(i + 5, i - 1), past1=f(i - 1, i - 2), past3=f(i - 1, i - 4), past6=f(i - 1, i - 7), R_last=s.iloc[i - 1])
F = pd.DataFrame([dict(region=rg, 결정월=t, **feat(rg, t)) for rg, t in zip(v.region, v.결정월)])
T = v.copy()
for c in ["G6", "past1", "past3", "past6", "R_last"]:
    T[c] = F[c].values
T.loc[T["결정월"] < "2015-07", "G6"] = np.nan
T.to_csv(os.path.join(A, f"모형입력표_10차_values_rtmsT{SUF}.csv"), index=False, encoding="utf-8-sig")
N = v.copy()
for k in ["past1", "past3", "past6"]:
    N[f"RTMS_{k}"] = F[k].values
N.to_csv(os.path.join(A, f"모형입력표_10차_values_rtmsin{SUF}.csv"), index=False, encoding="utf-8-sig")
gp = os.path.join(A, f"모형입력표_10차_values_gap{SUF}.csv")
if os.path.exists(gp):
    g = pd.read_csv(gp, encoding="utf-8-sig")[["region", "결정월", "갭3", "갭12"]]
    NG = N.merge(g, on=["region", "결정월"], how="left")
    NG.to_csv(os.path.join(A, f"모형입력표_10차_values_rtmsin_gap{SUF}.csv"), index=False, encoding="utf-8-sig")
    print("rtmsin_gap: 추가 열", [c for c in NG.columns if c.startswith("RTMS_") or c.startswith("갭")])
an = T[T["구간"] == "분석"]
print("rtmsT: G6 관측", an.G6.notna().sum(), "평균", round(an.G6.mean(), 2), "SD", round(an.G6.std(), 2), "급등비율", round((an.G6 >= 1).mean(), 3), "급락비율", round((an.G6 <= -1).mean(), 3))
print("rtmsin: 추가 열", [c for c in N.columns if c.startswith("RTMS_")])
