# -*- coding: utf-8 -*-
"""
[Y 품질 점검] 헤도닉 대체 지수의 분할 신뢰도 — 같은 달 거래를 무작위로 반씩 나눠 지수를 두 번 만들고, 두 지수의 6개월 변화율(G6) 상관을 본다.
  r_half = corr(G6_A, G6_B). 전체 표본 지수의 신뢰도(Spearman-Brown) r_full = 2r/(1+r) = '예측 가능한 분산의 상한'.
  원값과 3개월 후행 평균 두 가지, 2015-07~2026-03 결정월 기준. 반복 --reps 회 평균
출력 analysis/output/실거래월세지수_v3/분할신뢰도_17시도.csv
"""
import argparse, os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rtms_rent_index_v3 as v3, rtms_hedonic_imputation as H

ORIG = v3.load_sido


def g6(I):   # 결정월 t 기준 G6 = 100·(I_{t+5}/I_{t−1} − 1)
    return (I.shift(-5) / I.shift(1) - 1) * 100


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--sido", nargs="*")
    a = ap.parse_args(); rates = v3.load_rates(); umd = pd.read_csv(H.UMD, dtype=str, encoding="utf-8-sig")
    rows = []
    for s in (a.sido or v3.SIDOS):
        d0 = ORIG(s, rates)
        for rep in range(a.reps):
            m = np.random.default_rng(100 + rep).random(len(d0)) < 0.5
            idx = {}
            for half, sel in (("A", m), ("B", ~m)):
                v3.load_sido = lambda sido, rates, sel=sel: d0[sel].reset_index(drop=True)
                r = H.run(s, rates, umd).set_index("연월")
                idx[half] = r[["지수_헤도닉대체", "지수_헤도닉대체_연식경과"]]
            for col, nm in (("지수_헤도닉대체", "연식고정"), ("지수_헤도닉대체_연식경과", "연식경과")):
                for sm, f in (("원값", lambda x: x), ("3MA", lambda x: x.rolling(3).mean())):
                    A, B = g6(f(idx["A"][col])), g6(f(idx["B"][col]))
                    j = pd.concat([A, B], axis=1, keys=["A", "B"]).loc["2015-07":"2026-03"].dropna()
                    r_half = j.A.corr(j.B); rows.append(dict(시도=s, 반복=rep, 지수=nm, 평활=sm, r_half=r_half, r_full=2 * r_half / (1 + r_half), n월=len(j), G6_SD_A=j.A.std()))
        v3.load_sido = ORIG
        t = pd.DataFrame(rows); t = t[(t.시도 == s)].groupby(["지수", "평활"])[["r_half", "r_full"]].mean().round(2)
        print(s, "| " + ", ".join(f"{i[0]}·{i[1]} r_full {v.r_full:.2f}" for i, v in t.iterrows()), flush=True)
    T = pd.DataFrame(rows); out = os.path.join(v3.OUT, "분할신뢰도_17시도.csv")
    T.to_csv(out, index=False, encoding="utf-8-sig")
    S = T.groupby(["지수", "평활", "시도"])[["r_half", "r_full", "G6_SD_A"]].mean().reset_index()
    print("\n=== 시도 평균 r_full ==="); print(S.groupby(["지수", "평활"])["r_full"].agg(["mean", "median", "min", "max"]).round(2).to_string())
    print("\n=== 연식고정·3MA 시도별 ==="); print(S[(S.지수 == "연식고정") & (S.평활 == "3MA")].sort_values("r_full")[["시도", "r_half", "r_full", "G6_SD_A"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
