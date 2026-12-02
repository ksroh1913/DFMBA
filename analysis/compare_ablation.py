# -*- coding: utf-8 -*-
"""
[절제 비교] 네이버 검색 변수 4개를 넣은 모형(_abl_naver) vs 뺀 모형(_abl_base), h=6, 학습창 4·5년

입력  analysis/output/모형결과_10차_abl_base/{metrics_summary,predictions_h6}.csv
      analysis/output/모형결과_10차_abl_naver/{metrics_summary,predictions_h6}.csv
출력  analysis/output/절제비교_네이버/요약.csv, 연도별_MAE.csv, 부트스트랩.csv, 기여도_마지막창.csv (화면 출력 포함)

같은 환경에서 두 번 돌린 것이라 XGB 병렬 비결정성 외의 차이는 변수 추가 효과다. AR·Mom·Zero·Clim 은 두 실행이 같아야 한다(점검).
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import ANALYSIS_OUTPUT_DIR  # noqa: E402

BASE = os.path.join(ANALYSIS_OUTPUT_DIR, "모형결과_10차_abl_base")
NAV = os.path.join(ANALYSIS_OUTPUT_DIR, "모형결과_10차_abl_naver")
OUT = os.path.join(ANALYSIS_OUTPUT_DIR, "절제비교_네이버")
VALUES_NAV = os.path.join(ANALYSIS_OUTPUT_DIR, "모형입력표_10차_values_naver.csv")
COMMON = "2020-12"
MODELS = ["Ridge", "RF", "ET", "XGB", "Logit"]
NEW = ["V080_네이버_시도상대_Δ12", "V079_네이버_임차불안_Δ12log", "V079_네이버_월세비중_Δ12", "V079_네이버_월세일반_Δ12log"]


def load(d):
    return (pd.read_csv(os.path.join(d, "metrics_summary.csv"), encoding="utf-8-sig"),
            pd.read_csv(os.path.join(d, "predictions_h6.csv"), encoding="utf-8-sig"))


def summary(mb, mn):
    key = ["h", "W", "task", "model"]
    cols = {"reg": ["MAE"], "up": ["PR_AUC", "BSS", "F1_05"], "dn": ["PR_AUC", "BSS", "F1_05"]}
    rows = []
    m = mb.merge(mn, on=key, suffixes=("_base", "_naver"))
    for _, r in m.iterrows():
        for c in cols[r["task"]]:
            rows.append({"W": r["W"], "task": r["task"], "model": r["model"], "지표": c,
                         "base": round(r[f"{c}_base"], 3), "naver": round(r[f"{c}_naver"], 3),
                         "차이(naver−base)": round(r[f"{c}_naver"] - r[f"{c}_base"], 3)})
    return pd.DataFrame(rows)


def monthly_mae(p, model):
    r = p[(p.task == "reg") & (p.model == model)].copy()
    r["ae"] = (r["pred"] - r["y"]).abs()
    return r.groupby(["W", "t"])["ae"].mean()


def block_bootstrap(diff, block=6, n=2000, seed=0):
    """월별 차이 계열(naver−base)의 평균에 대한 블록 부트스트랩 95% 구간"""
    x = diff.values
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(len(x) / block))
    starts = np.arange(0, len(x) - block + 1)
    means = []
    for _ in range(n):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, nb)])[:len(x)]
        means.append(x[idx].mean())
    return np.percentile(means, [2.5, 97.5])


def last_window_contrib(pn):
    """마지막 결정월의 5년 창으로 XGB 를 다시 적합해 TreeSHAP(pred_contribs) 평균 절대값으로 새 변수의 기여 순위를 본다"""
    from sklearn.impute import SimpleImputer
    from xgboost import XGBRegressor, XGBClassifier
    df = pd.read_csv(VALUES_NAV, encoding="utf-8-sig")
    df["결정월"] = pd.PeriodIndex(df["결정월"], freq="M")
    expl = list(df.columns[11:])
    mom = ["past1", "past3", "past6"]
    dummies = pd.get_dummies(df["region"], prefix="R", dtype=float)
    X = pd.concat([df[mom + expl], dummies], axis=1)
    feats = list(X.columns)
    t = pd.Period(str(pn["t"].max()), "M")
    h, W = 6, 5
    s_hi, s_lo = t - h, t - h - 12 * W + 1
    tr = ((df["결정월"] >= s_lo) & (df["결정월"] <= s_hi)).values & df["G6"].notna().values
    out = []
    for task, y in [("reg", df["G6"]), ("up", (df["G6"] >= 1).astype(int)), ("dn", (df["G6"] <= -1).astype(int))]:
        Xtr = SimpleImputer(strategy="median").fit_transform(X[tr])
        kw = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=10, n_jobs=2, verbosity=0)
        m = (XGBRegressor(**kw) if task == "reg" else XGBClassifier(**kw)).fit(Xtr, y[tr])
        contrib = m.get_booster().predict(__import__("xgboost").DMatrix(Xtr), pred_contribs=True)[:, :-1]
        imp = pd.Series(np.abs(contrib).mean(axis=0), index=feats)
        share = imp / imp.sum() * 100
        rank = share.rank(ascending=False)
        for f in NEW:
            out.append({"task": task, "변수": f, "기여비중%": round(share[f], 2), "순위": int(rank[f]), "특성수": len(feats)})
        top = share.sort_values(ascending=False).head(5)
        out.append({"task": task, "변수": "[참고] 상위5: " + ", ".join(f"{k.split('_')[0]}({v:.1f})" for k, v in top.items()),
                    "기여비중%": np.nan, "순위": np.nan, "특성수": len(feats)})
    return pd.DataFrame(out), str(t), str(s_lo), str(s_hi)


def main():
    import argparse
    global NAV, OUT, VALUES_NAV, NEW, BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--treat", default="_abl_naver", help="비교 대상 실행의 tag (기본 _abl_naver)")
    ap.add_argument("--vars", nargs="*", default=NEW, help="추가한 변수 열 이름")
    ap.add_argument("--values", default=VALUES_NAV, help="추가 변수가 든 학습 데이터 CSV")
    ap.add_argument("--out", default=OUT, help="출력 폴더")
    ap.add_argument("--base", default="_abl_base", help="기준 실행의 tag (기본 _abl_base)")
    a = ap.parse_args()
    BASE = os.path.join(ANALYSIS_OUTPUT_DIR, "모형결과_10차" + a.base)
    NAV = os.path.join(ANALYSIS_OUTPUT_DIR, "모형결과_10차" + a.treat)
    OUT, VALUES_NAV, NEW = a.out, a.values, a.vars
    os.makedirs(OUT, exist_ok=True)
    mb, pb = load(BASE)
    mn, pn = load(NAV)

    # 0) 점검: 베이스라인 동일
    chk = pb[pb.model.isin(["AR(Ridge)", "Mom1(h×past1)", "Zero"])].merge(
        pn[pn.model.isin(["AR(Ridge)", "Mom1(h×past1)", "Zero"])], on=["h", "W", "t", "region", "task", "model"])
    print(f"점검: 베이스라인 예측 최대 차이 {np.abs(chk.pred_x - chk.pred_y).max():.2e} (0 이어야 함)")

    # 1) 요약 지표 (창별 전체 유효기간)
    s = summary(mb[mb.model.isin(MODELS)], mn[mn.model.isin(MODELS)])
    s.to_csv(os.path.join(OUT, "요약.csv"), index=False, encoding="utf-8-sig")
    print("\n=== 창별 전체 유효기간 (W=4: 2019-12~, W=5: 2020-12~) ===")
    print(s.pivot_table(index=["task", "지표", "model"], columns="W", values=["base", "naver", "차이(naver−base)"]).round(3).to_string())

    # 2) 공통 기간(2020-12~) 회귀 MAE·분류 PR-AUC
    print(f"\n=== 공통 기간({COMMON}~) ===")
    rows = []
    for W in sorted(pb.W.unique()):
        for model in ["RF", "ET", "XGB", "AR(Ridge)"]:
            for tag, p in [("base", pb), ("naver", pn)]:
                r = p[(p.W == W) & (p.task == "reg") & (p.model == model) & (p.t >= COMMON)]
                rows.append({"W": W, "model": model, "실행": tag, "MAE": (r.pred - r.y).abs().mean()})
    c = pd.DataFrame(rows).pivot_table(index=["W", "model"], columns="실행", values="MAE")
    c["차이"] = c["naver"] - c["base"]
    print(c.round(3).to_string())

    # 3) 연도별 MAE (ET·RF·XGB, W=5)
    yr = []
    for model in ["RF", "ET", "XGB"]:
        for tag, p in [("base", pb), ("naver", pn)]:
            m = monthly_mae(p, model).reset_index()
            m["연도"] = m["t"].str[:4]
            g = m.groupby(["W", "연도"])["ae"].mean().rename(f"{model}_{tag}")
            yr.append(g)
    y = pd.concat(yr, axis=1)
    for model in ["RF", "ET", "XGB"]:
        y[f"{model}_차이"] = y[f"{model}_naver"] - y[f"{model}_base"]
    y.to_csv(os.path.join(OUT, "연도별_MAE.csv"), encoding="utf-8-sig")
    print("\n=== 연도별 MAE 차이(naver−base, 음수 = 개선) ===")
    print(y[[f"{m}_차이" for m in ["RF", "ET", "XGB"]]].round(3).to_string())

    # 4) 월별 차이의 블록 부트스트랩 구간 + 개선 달 비율
    bs = []
    for W in sorted(pb.W.unique()):
        for model in ["RF", "ET", "XGB"]:
            a, b = monthly_mae(pb, model).loc[W], monthly_mae(pn, model).loc[W]
            d = (b - a).dropna()
            lo, hi = block_bootstrap(d)
            bs.append({"W": W, "model": model, "월평균차이": round(d.mean(), 4), "95%하한": round(lo, 4), "95%상한": round(hi, 4),
                       "개선달비율": round((d < 0).mean(), 3), "n개월": len(d)})
    bs = pd.DataFrame(bs)
    bs.to_csv(os.path.join(OUT, "부트스트랩.csv"), index=False, encoding="utf-8-sig")
    print("\n=== 월별 MAE 차이의 블록 부트스트랩(6개월 블록) 95% 구간 ===")
    print(bs.to_string(index=False))

    # 5) 마지막 창 기여도
    contrib, t, lo, hi = last_window_contrib(pn)
    contrib.to_csv(os.path.join(OUT, "기여도_마지막창.csv"), index=False, encoding="utf-8-sig")
    print(f"\n=== 새 변수 기여도 (XGB TreeSHAP, 결정월 {t} 의 5년 창 {lo}~{hi}) ===")
    print(contrib.to_string(index=False))
    print(f"\n출력: {OUT}")


if __name__ == "__main__":
    main()
