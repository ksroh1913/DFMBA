"""F_v7 3단계: (가) 스무딩한 실거래 Y의 성질 진단  (나) 정책지수 × 매매지수·월세지수 단순 비교.
모형 없이 자료만 본다.
(가) Y마다: 6개월 변화 표준편차, 월 변화 자기상관(지난달 흐름이 이어지나), 6개월 흐름 지속(지난 6개월 → 다음 6개월 상관),
     같은 결정월 R-ONE 6개월 변화와의 상관, 남은 계절성(월 효과가 유의한 시도 수).
(나) 정책 3열(전국 공통) × 앞으로 6개월 변화(G6): 매매 vs 월세, 학습기(2016.07~2020.12)·평가기(2021.01~2026.02).
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
OUT = os.path.join(EXP, "analysis", "output")
RES = os.path.join(EXP, "out")


def rd(tag):
    return pd.read_csv(os.path.join(OUT, f"모형입력표_{tag}.csv"), encoding="utf-8-sig")


rone = rd("R00_Y월세RONE_X기준")
YS = {"R-ONE 월세 (참고)": "R00_Y월세RONE_X기준", "Y10 원지수": "Y10_원지수", "Y11 STL 계절조정": "Y11_STL계절조정",
      "Y12 달 평균 계절조정": "Y12_달평균계절조정", "Y13 STL 계절조정 + 3개월 평균": "Y13_STL계절조정+3개월평균",
      "Y14 상태공간(추세+계절)": "Y14_상태공간추세계절", "Y16 목표만 양쪽 STL 추세": "Y16_목표만양쪽STL추세",
      "Y20 원지수 3개월 평균": "Y20_원지수3개월평균",
      "Y21 원지수 6개월 평균": "Y21_원지수6개월평균",
      "Y22 원지수 12개월 평균": "Y22_원지수12개월평균",
      "Y23 STL 계절조정 + 2개월 평균": "Y23_STL계절조정+2개월평균",
      "Y24 STL 계절조정 + 6개월 평균": "Y24_STL계절조정+6개월평균",
      "Y25 STL 계절조정 + 지수평활": "Y25_STL계절조정+지수평활",
      "Y26 STL 계절조정 + HP 필터": "Y26_STL계절조정+HP필터",
      "Y27 STL 계절조정 + 칼만 로컬 레벨": "Y27_STL계절조정+칼만로컬레벨",
      "매매 (참고)": "M01_Y매매_X기준"}
rows = []
for lab, tag in YS.items():
    d = rd(tag)
    ev = d[(d.결정월 >= "2021-01") & (d.결정월 <= "2026-02")]
    an = d[(d.결정월 >= "2015-01") & (d.결정월 <= "2026-02")].copy()
    an["prev1"] = an.groupby("region").past1.shift(1)
    ac = an[["past1", "prev1"]].dropna().corr().iloc[0, 1]
    cont = an[["past6", "G6"]].dropna().corr().iloc[0, 1]
    m = ev.merge(rone[["region", "결정월", "G6"]], on=["region", "결정월"], suffixes=("", "_R"))
    cr = m[["G6", "G6_R"]].dropna().corr().iloc[0, 1]
    an["월"] = pd.PeriodIndex(an.결정월, freq="M").month
    sig = 0
    for g, x in an.groupby("region"):
        x = x.dropna(subset=["past1"])
        if stats.f_oneway(*[x.past1[x.월 == k] for k in range(1, 13)]).pvalue < 0.05:
            sig += 1
    rows.append({"Y": lab, "6개월 변화 표준편차(평가기)": ev.G6.std(), "월 변화 자기상관": ac, "6개월 흐름 지속 상관": cont,
                 "R-ONE과 상관(같은 6개월)": cr, "월 효과 유의 시도(17개 중)": sig})
D = pd.DataFrame(rows)
D.to_csv(os.path.join(RES, "03_Y진단.csv"), index=False, encoding="utf-8-sig")
print(D.round(3).to_string(index=False))

# (나) 정책 × 매매·월세
POL = ["V090_정책_대출기조_Δ12", "V091_정책_세제기조_Δ12", "V092_정책_임대차기조_Δ12"]
pm = rd("M02_Y매매_X기준+새정책")
pr = rd("R04_Y월세RONE_X기준+새정책")
out = []
for per, (a, b) in {"학습기 16.07~20.12": ("2016-07", "2020-12"), "평가기 21.01~26.02": ("2021-01", "2026-02"), "전체 16.07~26.02": ("2016-07", "2026-02")}.items():
    for ylab, d in (("매매", pm), ("월세", pr)):
        x = d[(d.결정월 >= a) & (d.결정월 <= b)]
        nat = x.groupby("결정월")[POL + ["G6"]].mean()   # 전국 평균(17개 시도) — 정책은 전국 공통
        for c in POL:
            out.append({"기간": per, "Y": ylab, "정책": c.split("_")[2], "상관(시도 묶음)": x[[c, "G6"]].corr().iloc[0, 1],
                        "상관(전국 평균)": nat[[c, "G6"]].corr().iloc[0, 1]})
P = pd.DataFrame(out)
P.to_csv(os.path.join(RES, "03_정책x매매월세_상관.csv"), index=False, encoding="utf-8-sig")
print(P.pivot_table(index=["기간", "정책"], columns="Y", values="상관(전국 평균)").round(2))

# 정책이 기존 47개로 얼마나 설명되나(선형 R²): 매매·월세 공통 — 정보가 겹치는 정도
from sklearn.linear_model import LinearRegression  # noqa: E402
x = pm[(pm.결정월 >= "2016-07") & (pm.결정월 <= "2026-02")].dropna(subset=["G6"])
X47 = x[list(pm.columns[11:-3])].fillna(x[list(pm.columns[11:-3])].median())
for c in POL:
    print(c, "기존 47개로 설명되는 몫 R²", round(LinearRegression().fit(X47, x[c]).score(X47, x[c]), 2))
