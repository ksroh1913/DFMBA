# -*- coding: utf-8 -*-
"""
[중간발표 보완] 앙상블 평가 — 10차 롤링 예측(predictions_h6.csv)으로 사후 결합, 사전 지정 규칙 3개

E1 트리 동일가중       : (RF + ET + XGB)/3            회귀·급등·급락 모두
E2 트리+추세 동일가중  : 0.5·E1 + 0.5·Mom1             회귀만 (국면 결합 후보)
E3 적응 가중           : 후보 {RF, ET, XGB, Mom1, AR} 를 결정월 t 에서 '결과가 이미 알려진' 최근 12개 예측월(t−17 … t−6)의
                         지역 통합 MAE 역수로 가중 (누수 없음). 첫 12개월은 E1 로 대체. 회귀만
비교  개별 모형(AR·Mom1·RF·ET·XGB), 기준(Zero·Clim)
지표  회귀 MAE(전체·연도별·시도별), 사건 PR-AUC·BSS(전체·시도별), 블록 부트스트랩(6개월 블록) 95% 구간: E1 − 최선 개별 모형
출력  analysis/output/앙상블/ : 앙상블예측_h6_W{W}.csv, 요약_h6_W{W}.csv, 연도별_h6_W{W}.csv, 시도별_h6_W{W}.csv, 부트스트랩_h6_W{W}.csv
"""
import os, sys, json
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import ANALYSIS_OUTPUT_DIR  # noqa: E402

import argparse
_ap = argparse.ArgumentParser(); _ap.add_argument("--start", default=None, help="평가 시작 결정월(예: 2021-01). 앙상블 계산은 전체로 하고 채점만 이 달부터")
_ap.add_argument("--end", default=None, help="평가 마지막 결정월(예: 2026-03). 타깃마다 정답 확정 기간이 다를 때 같은 기간으로 맞추는 용도")
_ap.add_argument("--tag", default="", help="모형결과_10차<tag> 를 입력으로, 출력 앙상블<tag>"); _a = _ap.parse_args()
H = int(os.environ.get("H", "6"))   # F_v7: 3·12개월 뒤도 같은 규칙으로 (E3 창 = 결과가 알려진 최근 12개월 t−(H+11) … t−H)
SRC = os.path.join(ANALYSIS_OUTPUT_DIR, "모형결과_10차" + _a.tag, f"predictions_h{H}.csv")
OUT = os.path.join(ANALYSIS_OUTPUT_DIR, "앙상블" + _a.tag + ("_from" + _a.start.replace("-", "") if _a.start else "") + ("_to" + _a.end.replace("-", "") if _a.end else "")); os.makedirs(OUT, exist_ok=True)
TREES = ["RF", "ET", "XGB"]
CAND = ["RF", "ET", "XGB", "Mom1(h×past1)", "AR(Ridge)"]


def wide(p, task):
    q = p[p.task == task].pivot_table(index=["t", "region"], columns="model", values="pred").reset_index()
    y = p[p.task == task].groupby(["t", "region"])["y"].first().reset_index()
    clim = p[(p.task == task)].groupby(["t", "region"])["clim"].first().reset_index()
    return q.merge(y, on=["t", "region"]).merge(clim, on=["t", "region"], how="left").sort_values(["t", "region"]).reset_index(drop=True)


def add_ensembles_reg(w):
    w["E1_트리동일가중"] = w[TREES].mean(axis=1)
    w["E2_트리+추세"] = 0.5 * w["E1_트리동일가중"] + 0.5 * w["Mom1(h×past1)"]
    # E3 적응 가중
    months = sorted(w.t.unique()); mi = {m: i for i, m in enumerate(months)}
    err = {m: (w[m] - w.y).abs() for m in CAND}
    e3 = pd.Series(np.nan, index=w.index); wlog = []
    for m in months:
        i = mi[m]
        lo, hi = i - (H + 11), i - H
        mask_t = w.t == m
        if lo < 0:
            e3[mask_t] = w.loc[mask_t, "E1_트리동일가중"]; continue
        win = w.t.isin(months[lo:hi + 1])
        mae = {c: err[c][win].mean() for c in CAND}
        inv = {c: 1.0 / max(v, 1e-6) for c, v in mae.items()}
        s = sum(inv.values()); wts = {c: v / s for c, v in inv.items()}
        e3[mask_t] = sum(w.loc[mask_t, c] * wts[c] for c in CAND)
        wlog.append({"t": m, **{f"w_{c}": round(wts[c], 3) for c in CAND}})
    w["E3_적응가중"] = e3
    return w, pd.DataFrame(wlog)


def add_ensembles_cls(w):
    w["E1_트리동일가중"] = w[TREES].mean(axis=1)
    return w


def mae_table(w, models):
    return {m: float((w[m] - w.y).abs().mean()) for m in models}


def average_precision_score(y, p):
    o = np.argsort(-p, kind="mergesort"); y = y[o]
    tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def prauc(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    if y.sum() < 5 or y.sum() == len(y): return np.nan
    return average_precision_score(y, p)


def bss(y, p, clim):
    y = np.asarray(y, float); p = np.asarray(p, float); c = np.asarray(clim, float)
    b = np.mean((p - y) ** 2); bc = np.mean((c - y) ** 2)
    return float(1 - b / bc) if bc > 0 else np.nan


def block_boot(w, a, b, nboot=1000, block=6, seed=0):
    """E(a) − 모형(b) MAE 차이의 6개월 블록 부트스트랩 95% 구간 (월 단위 블록, 지역 함께 재표집)."""
    rng = np.random.default_rng(seed)
    months = sorted(w.t.unique()); nb = int(np.ceil(len(months) / block))
    da = (w[a] - w.y).abs(); db = (w[b] - w.y).abs()
    d_by_m = (da - db).groupby(w.t).mean().reindex(months).values
    blocks = [d_by_m[i:i + block] for i in range(0, len(months), block)]
    diffs = []
    for _ in range(nboot):
        pick = rng.integers(0, len(blocks), nb)
        diffs.append(np.concatenate([blocks[k] for k in pick]).mean())
    return float(np.nanmean(d_by_m)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def run(W):
    p = pd.read_csv(SRC, encoding="utf-8-sig")
    p = p[(p.h == H) & (p.W == W)]
    REG = ["Zero", "AR(Ridge)", "Mom1(h×past1)", "RF", "ET", "XGB"]
    wr, wlog = add_ensembles_reg(wide(p, "reg"))
    ENS_R = ["E1_트리동일가중", "E2_트리+추세", "E3_적응가중"]
    wu = add_ensembles_cls(wide(p, "up")); wd = add_ensembles_cls(wide(p, "dn"))
    if _a.start:
        wr = wr[wr.t >= _a.start].reset_index(drop=True); wu = wu[wu.t >= _a.start].reset_index(drop=True); wd = wd[wd.t >= _a.start].reset_index(drop=True)
    if _a.end:
        wr = wr[wr.t <= _a.end].reset_index(drop=True); wu = wu[wu.t <= _a.end].reset_index(drop=True); wd = wd[wd.t <= _a.end].reset_index(drop=True)
    CLS = ["Clim", "AR(Logit)", "RF", "ET", "XGB", "E1_트리동일가중"]
    # 요약
    rows = []
    for m in REG + ENS_R:
        rows.append({"task": "reg", "model": m, "MAE": mae_table(wr, [m])[m], "N": len(wr)})
    for task, w in [("up", wu), ("dn", wd)]:
        for m in CLS:
            rows.append({"task": task, "model": m, "PR_AUC": prauc(w.y, w[m]), "BSS": bss(w.y, w[m], w.clim), "n_pos": int(w.y.sum()), "N": len(w)})
    summ = pd.DataFrame(rows)
    # 연도별 MAE
    wr["year"] = wr.t.str[:4]
    yr = wr.groupby("year").apply(lambda g: pd.Series({m: (g[m] - g.y).abs().mean() for m in REG + ENS_R})).reset_index()
    # 시도별
    reg_rows = []
    for r, g in wr.groupby("region"):
        row = {"region": r, "N": len(g), **{f"MAE_{m}": (g[m] - g.y).abs().mean() for m in REG + ENS_R}}
        gu = wu[wu.region == r]; gd = wd[wd.region == r]
        for m in ["AR(Logit)", "RF", "ET", "XGB", "E1_트리동일가중"]:
            row[f"PRAUC_up_{m}"] = prauc(gu.y, gu[m]); row[f"PRAUC_dn_{m}"] = prauc(gd.y, gd[m])
        row["n_up"] = int(gu.y.sum()); row["n_dn"] = int(gd.y.sum())
        reg_rows.append(row)
    regtbl = pd.DataFrame(reg_rows)
    # 부트스트랩: 각 앙상블 − 최선 개별 트리(전체 MAE 기준) / − AR / − Mom1
    best_tree = min(TREES, key=lambda m: mae_table(wr, [m])[m])
    bb = []
    for e in ENS_R:
        for b in [best_tree, "AR(Ridge)", "Mom1(h×past1)"]:
            d, lo, hi = block_boot(wr, e, b)
            bb.append({"ensemble": e, "vs": b, "ΔMAE": d, "lo95": lo, "hi95": hi, "개선달비율": float((((wr[e] - wr.y).abs() - (wr[b] - wr.y).abs()).groupby(wr.t).mean() < 0).mean())})
    boot = pd.DataFrame(bb)
    # 저장
    keep = ["t", "region", "y"] + REG + ENS_R
    pred = wr[keep].copy()
    pred = pred.merge(wu[["t", "region", "y", "AR(Logit)", "E1_트리동일가중", "XGB"]].rename(columns={"y": "y_up", "AR(Logit)": "Pup_AR", "E1_트리동일가중": "Pup_E1", "XGB": "Pup_XGB"}), on=["t", "region"])
    pred = pred.merge(wd[["t", "region", "y", "AR(Logit)", "E1_트리동일가중", "XGB"]].rename(columns={"y": "y_dn", "AR(Logit)": "Pdn_AR", "E1_트리동일가중": "Pdn_E1", "XGB": "Pdn_XGB"}), on=["t", "region"])
    pred.to_csv(os.path.join(OUT, f"앙상블예측_h{H}_W{W}.csv"), index=False, encoding="utf-8-sig")
    summ.to_csv(os.path.join(OUT, f"요약_h{H}_W{W}.csv"), index=False, encoding="utf-8-sig")
    yr.to_csv(os.path.join(OUT, f"연도별_h{H}_W{W}.csv"), index=False, encoding="utf-8-sig")
    regtbl.to_csv(os.path.join(OUT, f"시도별_h{H}_W{W}.csv"), index=False, encoding="utf-8-sig")
    boot.to_csv(os.path.join(OUT, f"부트스트랩_h{H}_W{W}.csv"), index=False, encoding="utf-8-sig")
    wlog.to_csv(os.path.join(OUT, f"E3가중치_h{H}_W{W}.csv"), index=False, encoding="utf-8-sig")
    print(f"== W={W}  N={len(wr)}  {wr.t.min()}~{wr.t.max()}  best tree {best_tree}")
    print(summ.round(3).to_string(index=False))
    print(yr.round(2).to_string(index=False))
    print(boot.round(3).to_string(index=False))


if __name__ == "__main__":
    _ws = set(pd.read_csv(SRC, encoding="utf-8-sig", usecols=["W"])["W"])   # F_v6: 돌린 창만 (4년만 돌림)
    for W in (4, 5):
        if W in _ws:
            run(W)
