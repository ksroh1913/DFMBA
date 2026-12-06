"""F_v7 10단계 (실행B): 실거래 지수 스무딩을 더 일반적인 방법·여러 개월 평균으로 넓혀 보고, 조정한 지수를 X로도 넣어 본다.
모두 실시간(그때까지 자료만). 정의·열 구성은 01_make_Y.py 와 같음.

Y (실거래 지수를 Y로)
  Y20 원지수 3개월 평균     Y21 원지수 6개월 평균     Y22 원지수 12개월 평균 (12개월이라 계절이 저절로 상쇄)
  Y23 STL 계절조정 + 2개월 평균                       Y24 STL 계절조정 + 6개월 평균
  Y25 STL 계절조정 + 지수평활 (반감기 2개월: 최근 달에 더 큰 가중)
  Y26 STL 계절조정 + HP 필터 추세 (한쪽, 매달 그때까지 자료로, λ=14400 월별 표준)
  Y27 STL 계절조정 + 칼만 필터 로컬 레벨 (잡음과 수준을 나누는 가장 단순한 상태공간, 모수는 2020-12까지 자료)
X (Y = R-ONE 월세 그대로, 기준 47개 + 실거래 1·3·6개월 변화 3열을 어떤 지수로 만들었나만 다름)
  R20 원지수(= F_v6 S01)   R21 STL 계절조정   R22 계절조정 + 3개월 평균   R23 원지수 12개월 평균
"""
import os
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.filters.hp_filter import hpfilter
from statsmodels.tsa.statespace.structural import UnobservedComponents

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
OUT = os.path.join(EXP, "analysis", "output")
RES = os.path.join(EXP, "out")
MIN_N = 36

S = pd.read_csv(os.path.join(RES, "01_스무딩지수_로그.csv"), encoding="utf-8-sig", header=[0, 1], index_col=0)
S.index = pd.PeriodIndex(S.index, freq="M")
RAW, SA = S["Y10"], S["Y11"]
REG = list(RAW.columns)


def hp_rt(s):
    s = s.dropna()
    out = pd.Series(np.nan, index=RAW.index)
    for i in range(MIN_N, len(s) + 1):
        out[s.index[i - 1]] = hpfilter(s.values[:i], lamb=14400)[1][-1]
    return out


def ll_rt(s, fit_end="2020-12"):
    s = s.dropna()
    p = UnobservedComponents(s[:fit_end].values, level="local level").fit(disp=False).params
    lev = UnobservedComponents(s.values, level="local level").filter(p).filtered_state[0]
    return pd.Series(lev, index=s.index).reindex(RAW.index)


SER = {"Y20": RAW.rolling(3).mean(), "Y21": RAW.rolling(6).mean(), "Y22": RAW.rolling(12).mean(),
       "Y23": SA.rolling(2).mean(), "Y24": SA.rolling(6).mean(), "Y25": SA.ewm(halflife=2).mean()}
SER["Y26"] = SA.apply(hp_rt)
SER["Y27"] = SA.apply(ll_rt)
pd.concat(SER, axis=1).to_csv(os.path.join(RES, "10_추가스무딩지수_로그.csv"), encoding="utf-8-sig")

base = pd.read_csv(os.path.join(OUT, "모형입력표_R00_Y월세RONE_X기준.csv"), encoding="utf-8-sig")
y10 = pd.read_csv(os.path.join(OUT, "모형입력표_Y10_원지수.csv"), encoding="utf-8-sig")
K = ["region", "결정월"]


def panel(logS):
    rows = []
    for g in REG:
        s = logS[g]
        for t in pd.period_range("2014-01", "2026-09", freq="M"):
            L = t - 1
            last = s.get(L, np.nan)
            rec = {"region": g, "결정월": str(t), "R_last": 100 * np.exp(last) if pd.notna(last) else np.nan}
            for k in (1, 3, 6):
                rec[f"past{k}"] = 100 * (np.exp(last - s.get(L - k, np.nan)) - 1)
            for h in (3, 6):
                rec[f"G{h}"] = 100 * (np.exp(s.get(L + h, np.nan) - last) - 1)
            rows.append(rec)
    p = pd.DataFrame(rows)
    for h in (3, 6):
        full = p.groupby("결정월")[f"G{h}"].transform(lambda x: x.notna().sum() == len(REG))
        p[f"r{h}"] = np.where(full, p[f"G{h}"] - p.groupby("결정월")[f"G{h}"].transform("mean"), np.nan)
    return p


HEAD = ["region", "결정월", "구간", "R_last", "past1", "past3", "past6", "G3", "r3", "G6", "r6"]
TAG = {"Y20": "Y20_원지수3개월평균", "Y21": "Y21_원지수6개월평균", "Y22": "Y22_원지수12개월평균", "Y23": "Y23_STL계절조정+2개월평균",
       "Y24": "Y24_STL계절조정+6개월평균", "Y25": "Y25_STL계절조정+지수평활", "Y26": "Y26_STL계절조정+HP필터", "Y27": "Y27_STL계절조정+칼만로컬레벨"}
X47 = base[K + list(base.columns[11:])]
for k, tag in TAG.items():
    p = panel(SER[k])
    d = y10[K + ["구간"]].merge(p, on=K, how="left")[HEAD].merge(X47, on=K, how="left")
    d.to_csv(os.path.join(OUT, f"모형입력표_{tag}.csv"), index=False, encoding="utf-8-sig")

# X로 넣기: R-ONE Y 입력표 + 실거래 1·3·6개월 변화(어떤 지수냐만 다름)
XS = {"R20_X원실거래": RAW, "R21_X실거래STL계절조정": SA, "R22_X실거래계절조정3개월평균": S["Y13"], "R23_X실거래12개월평균": SER["Y22"]}
for tag, ser in XS.items():
    p = panel(ser)[K + ["past1", "past3", "past6"]].rename(columns={"past1": "RTMS_past1", "past3": "RTMS_past3", "past6": "RTMS_past6"})
    base.merge(p, on=K, how="left").to_csv(os.path.join(OUT, f"모형입력표_{tag}.csv"), index=False, encoding="utf-8-sig")

# 확인: R20 실거래 열이 F_v6 S01 과 같은지
M = os.path.dirname(EXP)  # 3_experiments
s01 = pd.read_csv(os.path.join(M, "06_F_v6_sub_experiments_12-04", "analysis", "output", "모형입력표_S01_실거래X.csv"), encoding="utf-8-sig")
r20 = pd.read_csv(os.path.join(OUT, "모형입력표_R20_X원실거래.csv"), encoding="utf-8-sig")
m = s01[K + ["RTMS_past6"]].merge(r20[K + ["RTMS_past6"]], on=K)
print("R20 vs S01 최대 차이", float((m.RTMS_past6_x - m.RTMS_past6_y).abs().max()))
print("완료")
