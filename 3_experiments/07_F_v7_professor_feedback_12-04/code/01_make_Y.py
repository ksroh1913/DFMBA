"""F_v7 1단계: 교수님 의견(12/04) — 실거래 지수를 계절·분기 요소를 반영해 스무딩한 뒤 Y로 쓴 입력표를 만든다.
+ 정책지수 보완: Y = 부동산원 매매가격지수 입력표(정책 없음 / 새 정책 3열).

원칙: 결정월 t 에는 t−1월까지 자료만 안다(팀 규칙 R_last = S(t−1)).
      스무딩도 '그때까지 자료만' 쓰는 실시간(한쪽) 방식으로 만든다 → 미래 정보 없음.
      예외 Y16: 목표(G6)만 전체 자료 STL 추세(양쪽)로, 설명용 모멘텀은 실시간 계절조정(Y11)으로.

정의(팀 model_values.py 와 같음): R_last_t = S(t−1), past_k = 100·(R_last_t / R_last_{t−k} − 1),
  G_h = 100·(R_last_{t+h} / R_last_t − 1), r_h = G_h − 같은 결정월 17개 시도 평균.
설명변수(12번째 열부터) = 중간발표 기준 47개(F_v6 S00) 그대로.

Y 목록
  Y10 원지수 (실거래 T1 실시간판, F_v6 Y01 과 같은 Y — 급등·급락 기준만 새로)
  Y11 STL 계절조정 (매달 그때까지 자료로 STL, 끝값)
  Y12 달 평균 계절요인 조정 (그때까지 같은 달 평균 변화를 빼기, 고전적 방법)
  Y13 STL 계절조정 + 3개월 이동평균 (분기 평활)
  Y14 상태공간 모형 (추세 + 12개월 계절, 칼만 필터 추세값; 모수는 2020-12까지 자료로 추정)
  Y16 목표만 양쪽 STL 추세 (모멘텀은 Y11)
  M01 Y = 부동산원 매매가격지수, X = 기준 47
  M02 Y = 부동산원 매매가격지수, X = 기준 47 + 새 정책 3열
"""
import os
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.structural import UnobservedComponents

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
M = os.path.dirname(EXP)  # 3_experiments
F6 = os.path.join(M, "06_F_v6_sub_experiments_12-04", "analysis", "output")
RT = os.path.join(M, "data", "from_F_v3_v4", "transaction_rent_index_11-25", "실거래월세지수_실시간판.csv")
RONE = os.path.join(M, "data", "processed", "부동산원_가격지수_아파트.csv")
OUT = os.path.join(EXP, "analysis", "output")
os.makedirs(OUT, exist_ok=True)
MIN_N = 36  # 계절조정을 시작하려면 최소 3년 자료

base = pd.read_csv(os.path.join(F6, "모형입력표_S00_기준_중간발표.csv"), encoding="utf-8-sig")
y01 = pd.read_csv(os.path.join(F6, "모형입력표_Y01_Y실거래_X중간발표.csv"), encoding="utf-8-sig")
f1 = pd.read_csv(os.path.join(M, "data", "team_final-model-v4_output", "모형입력표_10차_final1_TH.csv"), encoding="utf-8-sig")
POL = ["V090_정책_대출기조_Δ12", "V091_정책_세제기조_Δ12", "V092_정책_임대차기조_Δ12"]
REG = sorted(base.region.unique())

r = pd.read_csv(RT, encoding="utf-8-sig")
T = r[r.계열 == "T1_실시간"].pivot(index="ym", columns="지역", values="값")[REG]
T.index = pd.PeriodIndex([f"{i // 100}-{i % 100:02d}" for i in T.index], freq="M")


def stl_rt(s):
    """매달 그때까지 자료로 STL → 계절조정 끝값 (로그)."""
    ls = np.log(s.dropna())
    out = pd.Series(np.nan, index=s.index)
    for i in range(MIN_N, len(ls) + 1):
        sub = ls.iloc[:i]
        res = STL(sub.values, period=12, robust=True).fit()
        out[sub.index[-1]] = sub.values[-1] - res.seasonal[-1]
    return out


def month_rt(s):
    """그때까지 같은 달 평균 로그변화(전체 평균을 뺀 것)를 계절요인으로 보고 누적해서 뺀다."""
    ls = np.log(s.dropna())
    d = ls.diff()
    out = pd.Series(np.nan, index=s.index)
    for i in range(MIN_N, len(ls) + 1):
        dd = d.iloc[1:i]
        f = dd.groupby(dd.index.month).mean()
        f = f - f.mean()
        sf = pd.Series(dd.index.month.map(f).values, index=dd.index)
        sa = ls.iloc[0] + (dd - sf).cumsum()
        out[ls.index[i - 1]] = sa.iloc[-1]
    return out


def uc_rt(s, fit_end="2020-12"):
    ls = np.log(s.dropna())
    kw = dict(level="local linear trend", freq_seasonal=[{"period": 12, "harmonics": 3}])
    p = UnobservedComponents(ls[:fit_end].values, **kw).fit(disp=False).params
    res = UnobservedComponents(ls.values, **kw).filter(p)
    lev = res.filtered_state[0]
    out = pd.Series(np.nan, index=s.index)
    out[ls.index[MIN_N - 1:]] = lev[MIN_N - 1:]
    return out


def stl_full_trend(s):
    ls = np.log(s.dropna())
    return pd.Series(STL(ls.values, period=12, robust=True).fit().trend, index=ls.index).reindex(s.index)


SER = {"Y10": np.log(T)}
SER["Y11"] = T.apply(stl_rt)
print("Y11 STL 완료", flush=True)
SER["Y12"] = T.apply(month_rt)
SER["Y13"] = SER["Y11"].rolling(3).mean()
SER["Y14"] = T.apply(uc_rt)
print("Y14 상태공간 완료", flush=True)
FULLTR = T.apply(stl_full_trend)
pd.concat({k: v for k, v in SER.items()}, axis=1).to_csv(os.path.join(EXP, "out", "01_스무딩지수_로그.csv"), encoding="utf-8-sig")
FULLTR.to_csv(os.path.join(EXP, "out", "01_STL양쪽추세_로그.csv"), encoding="utf-8-sig")


def panel(logS, logT=None):
    """logS: 결정월 정보(모멘텀)용 로그 지수, logT: 목표용(없으면 같은 것)."""
    logT = logS if logT is None else logT
    rows = []
    for g in REG:
        s, tt = logS[g], logT[g]
        for t in pd.period_range("2014-01", "2026-09", freq="M"):
            L = t - 1
            def at(x, p):
                return x.get(p, np.nan)
            last = at(s, L)
            rec = {"region": g, "결정월": str(t), "R_last": 100 * np.exp(last) if pd.notna(last) else np.nan}
            for k in (1, 3, 6):
                rec[f"past{k}"] = 100 * (np.exp(last - at(s, L - k)) - 1)
            for h in (3, 6):
                rec[f"G{h}"] = 100 * (np.exp(at(tt, L + h) - at(tt, L)) - 1)
            rows.append(rec)
    p = pd.DataFrame(rows)
    for h in (3, 6):
        full = p.groupby("결정월")[f"G{h}"].transform(lambda x: x.notna().sum() == len(REG))
        p[f"r{h}"] = np.where(full, p[f"G{h}"] - p.groupby("결정월")[f"G{h}"].transform("mean"), np.nan)
    return p


def assemble(p, xsrc, extra=()):
    head = y01[["region", "결정월", "구간"]]
    d = head.merge(p, on=["region", "결정월"], how="left")
    d = d[["region", "결정월", "구간", "R_last", "past1", "past3", "past6", "G3", "r3", "G6", "r6"]]
    X = xsrc[["region", "결정월"] + list(xsrc.columns[11:])]
    d = d.merge(X, on=["region", "결정월"], how="left")
    for c in extra:
        d = d.merge(f1[["region", "결정월", c]], on=["region", "결정월"], how="left")
    return d


TAGS = {"Y10": "Y10_원지수", "Y11": "Y11_STL계절조정", "Y12": "Y12_달평균계절조정", "Y13": "Y13_STL계절조정+3개월평균", "Y14": "Y14_상태공간추세계절"}
for k, tag in TAGS.items():
    assemble(panel(SER[k]), base).to_csv(os.path.join(OUT, f"모형입력표_{tag}.csv"), index=False, encoding="utf-8-sig")
assemble(panel(SER["Y11"], FULLTR), base).to_csv(os.path.join(OUT, "모형입력표_Y16_목표만양쪽STL추세.csv"), index=False, encoding="utf-8-sig")

# 매매가격지수 Y
ro = pd.read_csv(RONE, encoding="utf-8-sig")
mm = ro[(ro.통계명 == "매매가격지수_아파트") & ro.자치구.isna()].pivot(index="연월", columns="광역지자체", values="값")[REG]
mm.index = pd.PeriodIndex(mm.index, freq="M")
pm = panel(np.log(mm))
assemble(pm, base).to_csv(os.path.join(OUT, "모형입력표_M01_Y매매_X기준.csv"), index=False, encoding="utf-8-sig")
assemble(pm, base, POL).to_csv(os.path.join(OUT, "모형입력표_M02_Y매매_X기준+새정책.csv"), index=False, encoding="utf-8-sig")

# 확인: Y10 이 F_v6 Y01 과 같은지
c = pd.read_csv(os.path.join(OUT, "모형입력표_Y10_원지수.csv"), encoding="utf-8-sig")
m = c.merge(y01[["region", "결정월", "G6", "past1"]], on=["region", "결정월"], suffixes=("", "_y01"))
print("Y10 vs Y01 G6 최대 차이", float((m.G6 - m.G6_y01).abs().max()), "past1", float((m.past1 - m.past1_y01).abs().max()))
print("완료")
