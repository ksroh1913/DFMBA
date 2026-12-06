"""지금 예측: 가장 최근 결정월의 17개 시·도 6개월 뒤 월세 변화율과 급등·급락 경보 (웹 서비스용).

  python 3_run/04_forecast.py                         # 1_input/model_input_latest.csv(없으면 model_input_final.csv)의 가장 최근 결정월
  python 3_run/04_forecast.py --month 2026-02 --values 1_input/model_input_final.csv --no-fill   # 과거 달로 돌려 평가 결과와 같은지 확인

평가(01_run_final.py)와 같은 방법을 가장 최근 달 하나에 적용한다. 저장된 모델 파일은 없고 매달 같은 방법으로 다시 학습한다(난수 고정이라 결과가 같음).
  - 결정월 T: R_last = R(T−1)이 17개 시·도 모두 있는 가장 늦은 달. 예측 = R(T+5) / R(T−1) − 1 (%), 즉 T−1월 → T+5월
  - 학습: 정답(6개월 뒤 변화율)이 확인된 결정월 s ≤ T−6 중 최근 4년(48개월 × 17 = 816행)
  - 변화율 = 앙상블3: RF·ET·XGB·추세(6×past1)·AR 을 결과가 확인된 최근 12개월(T−17 … T−6) 예측 오차의 역수로 가중
             → 이 12개월의 예측도 각 달의 4년 창으로 다시 학습해 계산 (평가와 같음)
  - 급등(≥ +1%) = 앙상블1(RF·ET·XGB 확률 평균), 급락(≤ −1%) = XGB 확률. 경보 = 확률 ≥ 학습창 사건 비율
  - 동인 분해: 02_shap_driver_groups.py 와 같은 동인 8개 정확 Shapley (배경 30행). 변화율은 앙상블1(트리 평균), 급등은 앙상블1, 급락은 XGB 를 설명
빈칸 처리: 최근 달은 공표가 늦은 변수가 비어 있다. 모델 규칙(학습창 중앙값)대로 두면 '보통 수준'으로 바뀌므로,
  기본은 그 시·도의 가장 최근 값으로 채운다(최대 6개월 전까지, 채운 열은 fill_log.csv 에 남김). --no-fill 이면 모델 규칙 그대로.
출력: results/forecast_<T>/ forecast.csv · forecast.json(웹용) · drivers.csv(동인 분해) · e3_weights.csv · fill_log.csv
"""
import argparse
import datetime as dt
import importlib.util
import itertools
import json
import math
import os
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("rm", os.path.join(EXP, "2_model", "rolling_models.py"))
rm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rm)
H, W, NB = 6, 4, 30
TREES = ["RF", "ET", "XGB"]
CAND = ["RF", "ET", "XGB", "Mom1(h×past1)", "AR(Ridge)"]
SIDO = ["서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종", "경기", "강원", "충북", "충남", "전북", "전남", "경북", "경남", "제주"]

# 동인 묶음 (02_shap_driver_groups.py 와 같음)
D1 = ("V009", "V010", "V011", "V012", "V013", "V015", "V017", "V074")
D2 = ("V021", "V022", "V023", "V024", "V038", "V072", "V077")
D3 = ("V002", "V003", "V004", "V007", "V026", "V031", "V036")
D4 = ("V005", "V006", "V032", "V035")
D5 = ("V037", "V061")
N1, N2, N3, N4, N5, N6 = "① 임차수요", "② 주택공급", "③ 매매·전세 가격", "④ 임대시장 수급", "⑤ 시장심리", "⑥ 금리·대출·거시"
SELF, REG = "월세 자체 흐름", "지역 표시"
ORDER = [N1, N2, N4, N5, N6, N3, SELF, REG]


def driver(f):
    if f.startswith("SENT_"):
        return N5
    if f in ("past1", "past3", "past6"):
        return SELF
    if f.startswith("R_"):
        return REG
    for code, name in ((D1, N1), (D2, N2), (D3, N3), (D4, N4), (D5, N5)):
        if f[:4] in code:
            return name
    return N6


def train_rows(df, y_all, t):
    trm = ((df["결정월"] >= t - H - 12 * W + 1) & (df["결정월"] <= t - H)).values & y_all.notna().values
    return df.loc[df.index[trm]].sort_values(["결정월", "region"]).index      # 평가와 같은 행 순서


def fill_latest(df, X, expl, t, max_back=6):
    """결정월 t 의 빈칸을 그 시·도의 가장 최근 값(최대 max_back개월 전)으로 채움"""
    te = (df["결정월"] == t).values
    log = []
    for c in expl:
        for i in df.index[te & X[c].isna().values]:
            r = df.at[i, "region"]
            past = df[(df["region"] == r) & (df["결정월"] < t) & (df["결정월"] >= t - max_back)]
            v = X.loc[past.index, c].dropna()
            if len(v):
                j = past.loc[v.index, "결정월"].idxmax()
                X.at[i, c] = X.at[j, c]
                log.append({"region": r, "열": c, "채운 값": X.at[j, c], "가져온 결정월": str(df.at[j, "결정월"])})
            else:
                log.append({"region": r, "열": c, "채운 값": np.nan, "가져온 결정월": "없음(모델 규칙: 학습창 중앙값)"})
    return pd.DataFrame(log, columns=["region", "열", "채운 값", "가져온 결정월"])


def reg_preds(df, X, feats, y_all, t, models):
    tr = train_rows(df, y_all, t)
    te = (df["결정월"] == t).values
    out = {"Mom1(h×past1)": H * df.loc[te, "past1"].values}
    for nm in ("AR(Ridge)", "RF", "ET", "XGB"):
        fs, mk = models[nm]
        out[nm] = mk().fit(X.loc[tr, feats[fs]].values, y_all.loc[tr].values).predict(X.loc[te, feats[fs]].values)
    return pd.DataFrame(out, index=df.loc[te, "region"].values), len(tr)


def shapley(ms, Xtr, Xte, fs, proba, rng):
    G = ORDER
    gid = np.array([G.index(driver(f)) for f in fs])
    n = len(G)
    masks = np.array(list(itertools.product([0, 1], repeat=n)), dtype=bool)
    mid = {tuple(m): k for k, m in enumerate(masks)}
    wt = {s: math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n) for s in range(n)}
    colmask = masks[:, gid]
    if proba:
        pr = lambda A: np.mean([m.predict_proba(A)[:, 1] for m in ms], axis=0) * 100   # noqa: E731
    else:
        pr = lambda A: np.mean([m.predict(A) for m in ms], axis=0)                     # noqa: E731
    bg = Xtr[rng.choice(len(Xtr), NB, replace=False)]
    big = np.repeat(bg[None, None, :, :], len(Xte), 0).repeat(len(masks), 1)
    big = np.where(colmask[None, :, None, :], Xte[:, None, None, :], big)
    v = pr(big.reshape(-1, len(fs))).reshape(len(Xte), len(masks), NB).mean(2)
    phi = np.zeros((len(Xte), n))
    for k, msk in enumerate(masks):
        for i in np.where(~msk)[0]:
            m2 = msk.copy()
            m2[i] = True
            phi[:, i] += wt[msk.sum()] * (v[:, mid[tuple(m2)]] - v[:, k])
    return phi, v[:, 0], v[:, -1], pr(Xte)


def main():
    ap = argparse.ArgumentParser()
    latest = os.path.join(EXP, "1_input", "model_input_latest.csv")
    ap.add_argument("--values", default=latest if os.path.exists(latest) else os.path.join(EXP, "1_input", "model_input_final.csv"))
    ap.add_argument("--month", default=None, help="예측할 결정월 (기본: 가장 최근)")
    ap.add_argument("--no-fill", action="store_true", help="최근 달 빈칸을 채우지 않음 (모델 규칙 = 학습창 중앙값)")
    ap.add_argument("--no-shap", action="store_true", help="동인 분해 생략")
    a = ap.parse_args()
    t0 = time.time()
    df, X, feats, expl = rm.load(None, a.values)
    y_all = df["G6"]
    full_r = df.groupby("결정월")["R_last"].apply(lambda s: s.notna().sum() == 17)
    T = pd.Period(a.month, "M") if a.month else max(m for m, ok in full_r.items() if ok)
    te = (df["결정월"] == T).values
    regions = df.loc[te, "region"].values
    fill = pd.DataFrame() if a.no_fill else fill_latest(df, X, expl, T)
    print(f"입력 {os.path.basename(a.values)} · 결정월 {T} (예측: {T - 1} → {T + 5}) · 빈칸 채움 {len(fill)}칸")

    reg_m = rm.models_for("reg", False)
    clf_m = rm.models_for("clf", False)
    # 1) 앙상블3 가중치: 결과가 확인된 최근 12개월(T−17 … T−6)의 예측 오차
    past = [T - k for k in range(17, 5, -1)]
    errs = {c: [] for c in CAND}
    for m in past:
        p, _ = reg_preds(df, X, feats, y_all, m, reg_m)
        y = y_all[(df["결정월"] == m).values].values
        for c in CAND:
            errs[c].append(np.abs(p[c].values - y))
    mae = {c: float(np.nanmean(np.concatenate(errs[c]))) for c in CAND}
    inv = {c: 1 / max(v, 1e-6) for c, v in mae.items()}
    wts = {c: v / sum(inv.values()) for c, v in inv.items()}
    print("  앙상블3 가중치:", {c.split("(")[0]: round(w, 3) for c, w in wts.items()}, f"({time.time() - t0:.0f}초)")
    # 2) 결정월 T 예측
    P, n_tr = reg_preds(df, X, feats, y_all, T, reg_m)
    P["E1"] = P[TREES].mean(axis=1)
    P["E3"] = sum(P[c] * wts[c] for c in CAND)
    tr = train_rows(df, y_all, T)
    Xtr, Xte = X.loc[tr, feats["full"]].values, X.loc[te, feats["full"]].values
    cls, fitted = {}, {}
    for ev, yb in (("up", (y_all.loc[tr] >= rm.THR_UP)), ("dn", (y_all.loc[tr] <= rm.THR_DN))):
        yb = yb.values.astype(int)
        clim = float(yb.mean())
        ms = {nm: clf_m[nm][1]().fit(Xtr, yb) for nm in TREES}
        fitted[ev] = ms
        pr = {nm: ms[nm].predict_proba(Xte)[:, 1] for nm in TREES}
        prob = np.mean([pr[nm] for nm in TREES], axis=0) if ev == "up" else pr["XGB"]
        cls[ev] = (prob, clim, pr)
    out = pd.DataFrame({
        "region": regions, "결정월": str(T), "기준월": str(T - 1), "예측월": str(T + 5),
        "R_last": df.loc[te, "R_last"].values, "지난6개월_변화율": df.loc[te, "past6"].values,
        "변화율_예측(%)": P["E3"].values, "변화율_트리평균(%)": P["E1"].values,
        "급등확률": cls["up"][0], "급등_기준율": cls["up"][1], "급등경보": cls["up"][0] >= cls["up"][1],
        "급락확률": cls["dn"][0], "급락_기준율": cls["dn"][1], "급락경보": cls["dn"][0] >= cls["dn"][1],
        "실제_변화율": y_all[te].values})
    out["순서"] = out["region"].map({r: i for i, r in enumerate(SIDO)})
    out = out.sort_values("순서").drop(columns="순서").reset_index(drop=True)
    od = os.path.join(EXP, "results", f"forecast_{T}")
    os.makedirs(od, exist_ok=True)
    out.to_csv(os.path.join(od, "forecast.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame([{"모형": c, "최근12개월_MAE": mae[c], "가중치": wts[c]} for c in CAND]).to_csv(
        os.path.join(od, "e3_weights.csv"), index=False, encoding="utf-8-sig")
    if len(fill):
        fill.to_csv(os.path.join(od, "fill_log.csv"), index=False, encoding="utf-8-sig")
    # 개별 모형 예측(점검용)
    ind = P[["AR(Ridge)", "Mom1(h×past1)", "RF", "ET", "XGB"]].add_prefix("변화율_").reset_index().rename(columns={"index": "region"})
    for ev in ("up", "dn"):
        for nm in TREES:
            ind[f"{ev}_{nm}"] = cls[ev][2][nm]
    ind.to_csv(os.path.join(od, "model_detail.csv"), index=False, encoding="utf-8-sig")

    # 3) 동인 분해
    drv = None
    if not a.no_shap:
        rows = []
        fs = feats["full"]
        ms_reg = [reg_m[nm][1]().fit(Xtr, y_all.loc[tr].values) for nm in TREES]
        for task, ms, proba in (("변화율", ms_reg, False), ("급등", [fitted["up"][nm] for nm in TREES], True), ("급락", [fitted["dn"]["XGB"]], True)):
            phi, base, full, direct = shapley(ms, Xtr, Xte, fs, proba, np.random.default_rng(7))
            for r, reg in enumerate(regions):
                for i, g in enumerate(ORDER):
                    rows.append({"과제": task, "region": reg, "동인": g, "기여": phi[r, i], "기준값": base[r], "예측": direct[r]})
            print(f"  동인 분해 {task}: Shapley 합 오차 {np.abs(phi.sum(1) + base - full).max():.1e}, 배경평균 vs 실제 {np.abs(full - direct).max():.3f} ({time.time() - t0:.0f}초)")
        drv = pd.DataFrame(rows)
        drv.to_csv(os.path.join(od, "drivers.csv"), index=False, encoding="utf-8-sig")

    # 4) 웹용 JSON
    J = {"model": "R19 (경제변수 32 + 심리 지역차, Y = 부동산원 아파트 월세지수)",
         "decision_month": str(T), "base_month": str(T - 1), "target_month": str(T + 5),
         "generated": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "train_rows": int(n_tr),
         "train_months": f"{T - H - 12 * W + 1} ~ {T - H}", "event_threshold_pct": [rm.THR_UP, rm.THR_DN],
         "filled_cells": int(len(fill)), "e3_weights": {c: round(w, 4) for c, w in wts.items()},
         "regions": []}
    for _, r in out.iterrows():
        e = {"region": r["region"], "rent_index_base": round(float(r["R_last"]), 3),
             "change_6m_pct": round(float(r["변화율_예측(%)"]), 3),
             "surge_prob": round(float(r["급등확률"]), 4), "surge_alert": bool(r["급등경보"]),
             "crash_prob": round(float(r["급락확률"]), 4), "crash_alert": bool(r["급락경보"])}
        if drv is not None:
            q = drv[(drv["region"] == r["region"]) & (drv["과제"] == "변화율")]
            e["drivers_change_pp"] = {g: round(float(v), 4) for g, v in zip(q["동인"], q["기여"])}
        J["regions"].append(e)
    J["avg_17"] = {"change_6m_pct": round(float(out["변화율_예측(%)"].mean()), 3),
                   "surge_alerts": int(out["급등경보"].sum()), "crash_alerts": int(out["급락경보"].sum())}
    with open(os.path.join(od, "forecast.json"), "w", encoding="utf-8") as f:
        json.dump(J, f, ensure_ascii=False, indent=1)

    pd.set_option("display.width", 200)
    show = out[["region", "R_last", "지난6개월_변화율", "변화율_예측(%)", "급등확률", "급등경보", "급락확률", "급락경보", "실제_변화율"]]
    print(show.round(3).to_string(index=False))
    print(f"\n17개 시·도 평균 변화율 예측 {out['변화율_예측(%)'].mean():.2f}% · 급등 경보 {int(out['급등경보'].sum())}곳 · 급락 경보 {int(out['급락경보'].sum())}곳")
    print(f"저장: results/forecast_{T}/ ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
