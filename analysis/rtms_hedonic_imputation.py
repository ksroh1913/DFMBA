# -*- coding: utf-8 -*-
"""
[비교 지수] 헤도닉 대체(imputation) 방식 실거래 월세지수 — 17개 시도
표본  rtms_rent_index_v3.py 의 주 지수와 같은 계약(월세·준월세, 2021-06 이후 신규만)
방법  ① 달마다(앞뒤 한 달 포함 3개월 묶음) 특성 회귀를 따로 추정
         ln(환산월세) = 법정동 효과 + b1·ln면적 + b2·ln면적² + 층구간 + 연식구간 + e,  가중 1/n(셀,월)
         법정동 효과는 거래가 적으면 시군구 평균 쪽으로 당김(가중합 W 에 대해 W/(W+K))
      ② 고정된 표준 바구니(표본에 한 번이라도 나온 모든 단지×면적, 기준층)에 그 달 회귀식을 적용해 값을 매김
      ③ 바구니 평균(로그)의 변화를 지수로 (2015-06 = 100)
      연식고정: 바구니 연식을 2021년 기준으로 고정(품질 불변) / 연식경과: 그 달의 실제 연식 사용
출력  analysis/output/실거래월세지수_v3/헤도닉대체_<시도>.csv, 헤도닉대체_17시도.csv, 헤도닉대체_계수요약.csv
사용  python analysis/rtms_hedonic_imputation.py [--max-seconds 100]  (끝날 때까지 반복) / --merge
"""
import argparse, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rtms_rent_index_v3 as v3  # noqa: E402

UMD = os.path.join(v3.SRC, "_aptseq_umd.csv")
K_SHRINK, REF_YEAR = 3.0, 2021
XCOLS = ["l면적", "l면적2"] + v3.FLOOR_COLS + ["입주0", "입주1", "연식6_10", "연식11_20", "연식21_30", "연식31"]
AGE_SLICE = slice(6, 12)
SEOUL_GU = {"11110": "종로구", "11140": "중구", "11170": "용산구", "11200": "성동구", "11215": "광진구", "11230": "동대문구", "11260": "중랑구", "11290": "성북구",
            "11305": "강북구", "11320": "도봉구", "11350": "노원구", "11380": "은평구", "11410": "서대문구", "11440": "마포구", "11470": "양천구", "11500": "강서구",
            "11530": "구로구", "11545": "금천구", "11560": "영등포구", "11590": "동작구", "11620": "관악구", "11650": "서초구", "11680": "강남구", "11710": "송파구", "11740": "강동구"}


def age_dummies(age):
    age = np.asarray(age)
    return np.column_stack([age <= 0, age == 1, (age >= 6) & (age <= 10), (age >= 11) & (age <= 20), (age >= 21) & (age <= 30), age >= 31]).astype(float)


def run(sido, rates, umd, by_sgg=False):
    d = v3.load_sido(sido, rates)
    u = umd[umd["sido"] == sido].drop_duplicates("aptSeq").set_index("aptSeq")["umdNm"]
    d["sgg"] = d["sggCd"].astype(str)
    d["dong"] = d["sgg"] + "|" + d["aptSeq"].astype(str).map(u).fillna("")
    d["w"] = 1.0 / d.groupby(["cell", "연월"])["ly"].transform("size")
    months = sorted(d["연월"].unique()); mi = {m: i for i, m in enumerate(months)}
    d["mi"] = d["연월"].map(mi); d = d.sort_values("mi").reset_index(drop=True)
    dcode, dnames = pd.factorize(d["dong"]); scode, snames = pd.factorize(d["sgg"])
    nd, ns = len(dnames), len(snames)
    d2s = pd.Series(scode).groupby(dcode).first().reindex(range(nd)).values
    X = d[XCOLS].values.astype(float); y = d["ly"].values; w = d["w"].values
    start = np.searchsorted(d["mi"].values, np.arange(len(months) + 1))
    # 표준 바구니
    b = d.drop_duplicates("cell")
    bd = pd.Series(dcode, index=d.index).loc[b.index].values
    by = b["buildYear"].values
    Xb_fix = np.column_stack([b["l면적"].values, b["l면적2"].values, np.zeros((len(b), 4)), age_dummies(REF_YEAR - by)])
    bs = pd.Series(scode, index=d.index).loc[b.index].values            # 바구니 셀의 시군구 코드 번호
    rows = []; grows = []
    for i, m in enumerate(months):
        lo, hi = start[max(i - 1, 0)], start[min(i + 2, len(months))]
        Xi, yi, wi, gi = X[lo:hi], y[lo:hi], w[lo:hi], dcode[lo:hi]
        Wg = np.bincount(gi, wi, nd); ok = Wg > 0
        xm = np.column_stack([np.bincount(gi, wi * Xi[:, j], nd) for j in range(Xi.shape[1])]); xm[ok] /= Wg[ok, None]
        ym = np.bincount(gi, wi * yi, nd); ym[ok] /= Wg[ok]
        Xd, yd = Xi - xm[gi], yi - ym[gi]
        A = (Xd * wi[:, None]).T @ Xd; A[np.diag_indices_from(A)] += 1e-6 * wi.sum()
        beta = np.linalg.solve(A, (Xd * wi[:, None]).T @ yd)
        a_raw = ym - xm @ beta                                   # 법정동 효과(원값)
        Ws = np.bincount(d2s[ok], Wg[ok], ns); a_s = np.bincount(d2s[ok], Wg[ok] * a_raw[ok], ns)
        a_all = a_s.sum() / Ws.sum(); a_s = np.where(Ws > 0, a_s / np.where(Ws > 0, Ws, 1), a_all)
        lam = Wg / (Wg + K_SHRINK)
        a = lam * np.where(ok, a_raw, 0) + (1 - lam) * a_s[d2s]
        res = yi - (a_raw[gi] + Xi @ beta); r2 = 1 - (wi * res ** 2).sum() / (wi * (yi - (wi * yi).sum() / wi.sum()) ** 2).sum()
        p_fix = a[bd] + Xb_fix @ beta
        Xb_act = Xb_fix.copy(); Xb_act[:, AGE_SLICE] = age_dummies(int(m[:4]) - by)
        p_act = a[bd] + Xb_act @ beta
        rows.append({"연월": m, "lp_fix": p_fix.mean(), "lp_act": p_act.mean(), "n": hi - lo, "동수": int(ok.sum()), "R2": r2,
                     **{"b_" + c: v for c, v in zip(XCOLS, beta)}})
        if by_sgg:                                                   # 같은 회귀식, 바구니만 시군구별로 평균 (지역 간 계수 공유)
            n_s = np.bincount(bs, minlength=ns); ok_s = n_s > 0
            n_obs = np.bincount(scode[lo:hi], minlength=ns)          # 그 달 묶음의 시군구별 실제 거래 수
            for k in np.where(ok_s)[0]:
                sel = bs == k
                grows.append({"연월": m, "sggCd": snames[k], "lp_fix": p_fix[sel].mean(), "lp_act": p_act[sel].mean(), "바구니셀수": int(n_s[k]), "거래수": int(n_obs[k])})
    r = pd.DataFrame(rows).set_index("연월")
    base = v3.BASE_YM if v3.BASE_YM in r.index else r.index[0]
    r["지수_헤도닉대체"] = np.exp(r["lp_fix"] - r.loc[base, "lp_fix"]) * 100
    r["지수_헤도닉대체_연식경과"] = np.exp(r["lp_act"] - r.loc[base, "lp_act"]) * 100
    r.insert(0, "시도", sido); r["바구니셀수"] = len(b); r["법정동수"] = nd
    if by_sgg:
        g = pd.DataFrame(grows)
        b0 = g[g["연월"] == base].set_index("sggCd")
        g["지수_헤도닉대체"] = np.exp(g["lp_fix"] - g["sggCd"].map(b0["lp_fix"])) * 100
        g["지수_헤도닉대체_연식경과"] = np.exp(g["lp_act"] - g["sggCd"].map(b0["lp_act"])) * 100
        g.insert(0, "시도", sido)
        return r.reset_index(), g
    return r.reset_index()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max-seconds", type=float, default=100); ap.add_argument("--merge", action="store_true")
    ap.add_argument("--gu", action="store_true", help="서울 25개 구 단위 지수(같은 회귀식, 바구니만 구별) → 헤도닉대체_서울구.csv")
    a = ap.parse_args(); t0 = time.time()
    if a.gu:
        rates = v3.load_rates(); umd = pd.read_csv(UMD, dtype=str, encoding="utf-8-sig")
        r, g = run("서울", rates, umd, by_sgg=True)
        g["구"] = g["sggCd"].astype(str).map(SEOUL_GU)
        un = sorted(g.loc[g["구"].isna(), "sggCd"].unique()); assert not un, f"이름 없는 시군구 코드 {un}"
        g = g[["시도", "구", "sggCd", "연월", "지수_헤도닉대체", "지수_헤도닉대체_연식경과", "바구니셀수", "거래수"]]
        g.to_csv(os.path.join(v3.OUT, "헤도닉대체_서울구.csv"), index=False, encoding="utf-8-sig")
        last = g[g["연월"] == g["연월"].max()].sort_values("지수_헤도닉대체")
        print(f"서울 구별 저장: 구 {g['구'].nunique()}개, {g['연월'].min()}~{g['연월'].max()} ({time.time()-t0:.0f}s)")
        print(last[["구", "지수_헤도닉대체", "지수_헤도닉대체_연식경과", "바구니셀수", "거래수"]].round(1).to_string(index=False)); return
    if not a.merge:
        rates = v3.load_rates(); umd = pd.read_csv(UMD, dtype=str, encoding="utf-8-sig")
        for s in v3.SIDOS:
            f = os.path.join(v3.OUT, f"헤도닉대체_{s}.csv")
            if os.path.exists(f): continue
            if time.time() - t0 > a.max_seconds: print("시간 초과 — 다시 실행"); return
            r = run(s, rates, umd); r.to_csv(f, index=False, encoding="utf-8-sig")
            print(f"{s}: 2026-08 {r.set_index('연월')['지수_헤도닉대체'].get('2026-08', np.nan):.1f} / 연식경과 {r.set_index('연월')['지수_헤도닉대체_연식경과'].get('2026-08', np.nan):.1f}, R2 평균 {r['R2'].mean():.2f}, 법정동 {r['법정동수'].iloc[0]} ({time.time()-t0:.0f}s)", flush=True)
    fs = [os.path.join(v3.OUT, f"헤도닉대체_{s}.csv") for s in v3.SIDOS]
    if all(os.path.exists(f) for f in fs):
        allr = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in fs], ignore_index=True)
        allr[["시도", "연월", "지수_헤도닉대체", "지수_헤도닉대체_연식경과", "n", "동수", "R2"]].to_csv(os.path.join(v3.OUT, "헤도닉대체_17시도.csv"), index=False, encoding="utf-8-sig")
        bc = [c for c in allr.columns if c.startswith("b_")]
        allr.groupby("시도")[bc + ["R2"]].mean().round(4).to_csv(os.path.join(v3.OUT, "헤도닉대체_계수요약.csv"), encoding="utf-8-sig")
        print("합본 저장")


if __name__ == "__main__":
    main()
