# -*- coding: utf-8 -*-
"""
[v3] 실거래 헤도닉 아파트 월세지수 — 17개 시도 (2026-11-07 확정 회귀식)

표본  raw/_compact_rtms_v2/<시도>.csv (전세+월세 실거래, 갱신 포함 압축본)에서
      월세 > 0, 준전세(보증금 > 240×월세) 제외 → 월세·준월세만, 2021-06 이후 계약유형 '갱신' 제외(신규만),
      셀 안 2건 미만 제외, 연도별 1·99% 윈저라이즈(로그)
주 지수  ln(환산월세) = a_셀 + t_연월 + Σ β·층구간 + γ0·입주0 + γ1·입주1 + e,  가중 1/n(셀,월)
        셀 = aptSeq × 전용면적(2자리), 층구간 = 1층 / 2~3층 / [4~9층 기준] / 10~19층 / 20층+
보조    순월세(보증금 ≤ 12×월세), 보증금통제(ln 월세 ~ … + δ ln(보증금+1)), 통합(준전세 포함; 부동산원 비교용),
        거래가중(가중 없음; 참고), 연식참고(고정효과 없음: t + ln면적 + ln면적² + 층구간 + 연식구간 + 시군구 FE)
출력  analysis/output/실거래월세지수_v3/지수_<시도>.csv, 계수_<시도>.json, 실거래월세지수_17시도.csv, 계수표.csv, _state.json
사용  python analysis/rtms_rent_index_v3.py [--max-seconds 35] (끝날 때까지 반복)  /  --merge
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import ANALYSIS_OUTPUT_DIR, PROCESSED_DIR, RAW_DIR  # noqa: E402

SRC = os.path.join(RAW_DIR, "_compact_rtms_v2")
OUT = os.path.join(ANALYSIS_OUTPUT_DIR, "실거래월세지수_v3")
STATE = os.path.join(OUT, "_state.json")
CONV = os.path.join(PROCESSED_DIR, "부동산원_전월세전환율_아파트.csv")
BASE_YM, LAST_YM, MIN_CELL = "2015-06", "2026-09", 2
RENEW_FROM = "2021-06"
SIDOS = ["서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종", "경기", "강원", "충북", "충남", "전북", "전남", "경북", "경남", "제주"]
STEPS = ["main", "trade", "pure", "depctl", "total", "pooled"]
FLOOR_COLS = ["층1", "층2_3", "층10_19", "층20"]
AGE_COLS = ["연식2_5", "연식6_10", "연식11_20", "연식21_30", "연식31"]


def load_rates():
    r = pd.read_csv(CONV, encoding="utf-8-sig")
    r = r[r["자치구"].isna() | (r["자치구"].astype(str).str.strip() == "")]
    return r.set_index(["광역지자체", "연월"])["값"].astype(float).sort_index()


def load_sido(sido, rates, include_junjeonse=False):
    d = pd.read_csv(os.path.join(SRC, f"{sido}.csv"), encoding="utf-8-sig")
    d = d[d["monthlyRent"] > 0].copy()
    d["연월"] = d["dealYear"].astype(int).astype(str) + "-" + d["dealMonth"].astype(int).astype(str).str.zfill(2)
    d = d[d["연월"] <= LAST_YM]
    # 갱신 제외 (2021-06 이후 표시분만; 그 전·표시 없음은 유지)
    ct = d["contractType"].astype(str)
    d = d[~((d["연월"] >= RENEW_FROM) & (ct == "갱신"))]
    if not include_junjeonse:
        d = d[d["deposit"] <= 240 * d["monthlyRent"]]
    rr = rates.loc[sido]
    rr = rr.reindex(sorted(set(rr.index) | set(d["연월"].unique()))).ffill()
    d["전환율"] = d["연월"].map(rr)
    d = d[d["전환율"].notna()]
    d["환산월세"] = d["monthlyRent"] + d["deposit"] * (d["전환율"] / 100) / 12
    d = d[(d["환산월세"] > 0) & (d["excluUseAr"] > 0)]
    d["ly"] = np.log(d["환산월세"].astype(float))
    lo = d.groupby("dealYear")["ly"].transform(lambda s: s.quantile(0.01))
    hi = d.groupby("dealYear")["ly"].transform(lambda s: s.quantile(0.99))
    d["ly"] = d["ly"].clip(lo, hi)
    d["cell"] = d["aptSeq"].astype(str) + "|" + d["excluUseAr"].round(2).astype(str)
    d = d[d.groupby("cell")["ly"].transform("size") >= MIN_CELL]
    fl = d["floor"].fillna(5)
    d["층1"] = (fl <= 1).astype(float); d["층2_3"] = fl.between(2, 3).astype(float)
    d["층10_19"] = fl.between(10, 19).astype(float); d["층20"] = (fl >= 20).astype(float)
    age = d["dealYear"] - d["buildYear"]
    d["입주0"] = (age <= 0).astype(float); d["입주1"] = (age == 1).astype(float)
    d["연식2_5"] = age.between(2, 5).astype(float); d["연식6_10"] = age.between(6, 10).astype(float)
    d["연식11_20"] = age.between(11, 20).astype(float); d["연식21_30"] = age.between(21, 30).astype(float); d["연식31"] = (age >= 31).astype(float)
    d["l면적"] = np.log(d["excluUseAr"].astype(float)); d["l면적2"] = d["l면적"] ** 2
    d["l보증금"] = np.log(d["deposit"].astype(float) + 1.0)
    d["ly_rent"] = np.log(d["monthlyRent"].astype(float))
    d["m2당"] = d["환산월세"] / d["excluUseAr"]
    return d.reset_index(drop=True)


def fe_fit(d, ycol, group, ctrl, weighted):
    """group 고정효과 흡수 후 [연월더미 | ctrl] 가중최소제곱. 반환 tau(Series, 기준월 0), beta(dict), comp_t."""
    months = np.array(sorted(d["연월"].unique()))
    anchor = BASE_YM if BASE_YM in months else months[0]
    others = [m for m in months if m != anchor]
    midx = {m: i for i, m in enumerate(others)}
    n, T = len(d), len(others)
    rows = np.arange(n)
    mcol = d["연월"].map(midx); keep = mcol.notna().values
    dummies = sp.csr_matrix((np.ones(keep.sum()), (rows[keep], mcol[keep].astype(int).values)), shape=(n, T))
    X = sp.hstack([dummies, sp.csr_matrix(np.column_stack([d[c].values for c in ctrl]))]).tocsr() if ctrl else dummies
    y = d[ycol].values
    w = (1.0 / d.groupby([group, "연월"])[ycol].transform("size").values) if weighted else np.ones(n)
    codes, _ = pd.factorize(d[group]); C = codes.max() + 1
    G = sp.csr_matrix((np.ones(n), (rows, codes)), shape=(n, C))
    Wd = sp.diags(w); Wc = np.asarray(G.T @ w).ravel(); Dinv = sp.diags(1.0 / Wc)
    GWX = (G.T @ (Wd @ X)).tocsr(); GWy = G.T @ (w * y)
    XtWX = (X.T @ Wd @ X).toarray() - (GWX.T @ Dinv @ GWX).toarray()
    XtWy = X.T @ (w * y) - GWX.T @ (Dinv @ GWy)
    beta = np.linalg.lstsq(XtWX, XtWy, rcond=1e-10)[0]
    tau = pd.Series({m: beta[i] for m, i in midx.items()}); tau[anchor] = 0.0; tau = tau.reindex(months)
    b = dict(zip(ctrl, beta[T:]))
    xb = X @ beta
    a_c = np.asarray(G.T @ (w * (y - xb))).ravel() / Wc
    comp_i = a_c[codes] + (xb - dummies @ beta[:T])
    comp_t = pd.Series(comp_i).groupby(d["연월"].values).mean().reindex(months)
    return tau, b, comp_t


def to_index(tau, months):
    return (np.exp(tau - tau.get(BASE_YM, tau.iloc[0])) * 100).reindex(months)


def run_step(sido, step, rates, months_ref=None):
    MAIN_CTRL = FLOOR_COLS + ["입주0", "입주1"]
    if step == "total":
        d = load_sido(sido, rates, include_junjeonse=True)
        tau, b, _ = fe_fit(d, "ly", "cell", MAIN_CTRL, True)
        return {"지수_통합": to_index(tau, sorted(d["연월"].unique())), "표본수_통합": d["연월"].value_counts()}, b
    d = load_sido(sido, rates)
    months = sorted(d["연월"].unique())
    if step == "main":
        tau, b, comp = fe_fit(d, "ly", "cell", MAIN_CTRL, True)
        m_t = d.groupby("연월")["ly"].mean()
        res = {"지수_주": to_index(tau, months), "표본수": d["연월"].value_counts(), "셀수": d.groupby("연월")["cell"].nunique(),
               "단순평균지수": np.exp(m_t - m_t.get(BASE_YM)) * 100, "m2당환산월세_중위": d.groupby("연월")["m2당"].median(),
               "구성효과": comp}
        return res, b
    if step == "trade":
        tau, b, _ = fe_fit(d, "ly", "cell", MAIN_CTRL, False)
        return {"지수_거래가중": to_index(tau, months)}, b
    if step == "pure":
        p = d[d["deposit"] <= 12 * d["monthlyRent"]]
        p = p[p.groupby("cell")["ly"].transform("size") >= MIN_CELL].reset_index(drop=True)
        if len(p) < 2000 or p["연월"].nunique() < 24:
            return {"지수_순월세": pd.Series(np.nan, index=months), "표본수_순월세": pd.Series(0, index=months)}, {}
        tau, b, _ = fe_fit(p, "ly", "cell", MAIN_CTRL, True)
        return {"지수_순월세": to_index(tau, months), "표본수_순월세": p["연월"].value_counts()}, b
    if step == "depctl":
        tau, b, _ = fe_fit(d, "ly_rent", "cell", MAIN_CTRL + ["l보증금"], True)
        return {"지수_보증금통제": to_index(tau, months)}, b
    if step == "pooled":
        d["sgg"] = d["sggCd"].astype(str)
        tau, b, _ = fe_fit(d, "ly", "sgg", ["l면적", "l면적2"] + FLOOR_COLS + AGE_COLS, False)
        return {"지수_연식참고": to_index(tau, months)}, b
    raise ValueError(step)


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE, encoding="utf-8"))
    return {"done": [], "coefs": {}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seconds", type=float, default=35)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--sido", nargs="*", default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    st = load_state()
    if a.merge:
        parts = []
        for s in SIDOS:
            p = os.path.join(OUT, f"지수_{s}.csv")
            if os.path.exists(p): parts.append(pd.read_csv(p, encoding="utf-8-sig"))
        allidx = pd.concat(parts, ignore_index=True)
        allidx.to_csv(os.path.join(OUT, "실거래월세지수_17시도.csv"), index=False, encoding="utf-8-sig")
        rows = []
        for key, b in st["coefs"].items():
            s, step = key.split("|")
            for v, x in b.items(): rows.append({"광역지자체": s, "지수": step, "변수": v, "계수": round(float(x), 4), "효과%": round((np.exp(float(x)) - 1) * 100, 2)})
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "계수표.csv"), index=False, encoding="utf-8-sig")
        print(f"합본 {allidx.shape}, 시도 {allidx['광역지자체'].nunique()}개")
        return
    t0 = time.time(); rates = load_rates()
    for sido in (a.sido or SIDOS):
        for step in STEPS:
            key = f"{sido}|{step}"
            if key in st["done"]: continue
            if time.time() - t0 > a.max_seconds:
                print(f"시간 한도 — 남은 단계 {sum(1 for s in SIDOS for t in STEPS if f'{s}|{t}' not in st['done'])}개 (다시 실행)"); return
            t1 = time.time()
            res, b = run_step(sido, step, rates)
            p = os.path.join(OUT, f"지수_{sido}.csv")
            tbl = pd.read_csv(p, encoding="utf-8-sig").set_index("연월") if os.path.exists(p) else pd.DataFrame(index=pd.Index([], name="연월"))
            for col, ser in res.items():
                ser = pd.Series(ser); ser.index = ser.index.astype(str)
                tbl = tbl.reindex(sorted(set(tbl.index) | set(ser.index)))
                tbl[col] = ser.reindex(tbl.index)
            tbl.index.name = "연월"; tbl.insert(0, "광역지자체", sido) if "광역지자체" not in tbl.columns else None
            tbl.reset_index().to_csv(p, index=False, encoding="utf-8-sig")
            st["done"].append(key); st["coefs"][key] = {k: float(v) for k, v in b.items()}
            json.dump(st, open(STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            last = {k: float(pd.Series(v).iloc[-1]) for k, v in res.items() if k.startswith("지수")}
            print(f"- {sido} {step}: {last} 계수 { {k: round(v, 3) for k, v in b.items()} } ({time.time() - t1:.0f}s)", flush=True)
    print("done")


if __name__ == "__main__":
    main()
