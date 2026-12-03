"""10단계: 다른 지수화 방법 3가지 (모두 실시간판 = 그 달까지 자료만, 나중에 값이 바뀌지 않음). 17개 시도.
정제 자료·가격 정의(log ㎡당 환산월세)는 T1과 같다.

S  층화 중위값 (호주 ABS식 mix-adjustment)
   칸 = 시군구 × 면적대(<40·40~60·60~85·85~102·102㎡~) × 연식대(0~5·6~10·11~20·21년~)
   월 변화 = Σ w_s·(이번 달 칸 중위값 − 지난달 칸 중위값) ÷ Σ w_s   (두 달 모두 3건 이상인 칸만)
   w_s = 직전 24개월 그 칸의 거래 수(재고 비중 대용)
D  헤도닉 이중대체 (영국 ONS 임대료지수 방식)
   달마다 따로 회귀: log 가격 = 시군구 + 면적대 + 연식대 + 층(1층·2~4층·20층~) + 입주 1~2년 차
   고정 바구니 = 직전 해 거래. 월 변화 = 바구니 평균[X·(β_t − β_t−1)]  (두 달 모두 추정된 시군구의 거래만)
R  반복임대 (Case-Shiller 3단계 가중)
   같은 셀의 연속 두 거래월(셀·월 평균 = 한 표) 쌍. 24개월 창 안의 쌍으로
   ① Δlog = δ_t2 − δ_t1 최소제곱 ② 잔차² = a + b·간격 ③ 가중 1/(a + b·간격)으로 다시 추정 → 창의 마지막 달 변화만 이어 붙임
출력: work/alt_realtime.pkl {"S_층화중위", "D_이중대체", "R_반복임대"} (2020.01 = 100, 2021.06 단절 보정)
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr

from rentlib import SIDO, WORK, fix_break, ma3, to_index

AREA_BINS = [0, 40, 60, 85, 102, 1e9]
AGE_BINS = [-1, 5, 10, 20, 1e9]


def prep(d):
    d = d.copy()
    d["ab"] = pd.cut(d["area"], AREA_BINS, labels=False).astype(int)
    d["gb"] = pd.cut(d["age"], AGE_BINS, labels=False).fillna(3).astype(int)
    d["sgg"] = d["sgg"].astype(str)
    return d


def chain(ch, months):
    s = pd.Series(ch, index=months[1:]).sort_index()
    logs = s.fillna(0).cumsum()
    logs.loc[months[0]] = 0.0
    return logs.sort_index(), int(s.isna().sum())


# ---------- S 층화 중위값 ----------
def strat_median(d):
    d = prep(d)
    d["st"] = d["sgg"] + "_" + d["ab"].astype(str) + "_" + d["gb"].astype(str)
    g = d.groupby(["ym", "st"])["y"].agg(["median", "size"]).unstack()
    med, n = g["median"], g["size"].fillna(0)
    months = list(med.index)
    w = n.rolling(24, min_periods=1).sum().shift(1)          # 직전 24개월 거래 수
    ch = []
    for i in range(1, len(months)):
        a, b = months[i - 1], months[i]
        ok = (n.loc[a] >= 3) & (n.loc[b] >= 3)
        ww = w.loc[b][ok].fillna(0)
        if ww.sum() <= 0:
            ch.append(np.nan)
            continue
        ch.append(float(((med.loc[b][ok] - med.loc[a][ok]) * ww).sum() / ww.sum()))
    return chain(ch, months)


# ---------- D 헤도닉 이중대체 ----------
def design(d, sggs):
    n = len(d)
    cols = [np.ones(n)]
    names = ["c"]
    for s in sggs[1:]:
        cols.append((d["sgg"].values == s).astype(float))
        names.append("sgg_" + s)
    for k in range(1, 5):
        cols.append((d["ab"].values == k).astype(float))
        names.append(f"ab{k}")
    for k in range(1, 4):
        cols.append((d["gb"].values == k).astype(float))
        names.append(f"gb{k}")
    for c in ["fl1", "fl2", "fl20", "new0", "new1"]:
        cols.append(d[c].values.astype(float))
        names.append(c)
    return np.column_stack(cols), names


def double_imp(d):
    d = prep(d)
    sggs = sorted(d["sgg"].unique())
    months = sorted(d["ym"].unique())
    beta, seen = {}, {}
    for m in months:
        x = d[d["ym"] == m]
        X, _ = design(x, sggs)
        obs = X.sum(axis=0) > 0
        b = np.full(X.shape[1], np.nan)
        b[obs] = np.linalg.lstsq(X[:, obs], x["y"].values, rcond=None)[0]
        beta[m], seen[m] = b, obs
    ch = []
    for i in range(1, len(months)):
        a, m = months[i - 1], months[i]
        bk = d[d["year"] == m // 100 - 1]
        if bk.empty:
            bk = d[d["ym"] <= a]
        Xb, _ = design(bk, sggs)
        both = seen[a] & seen[m]
        rows = (Xb[:, ~both].sum(axis=1) == 0)          # 바구니 중 두 달 모두 추정된 특성만 가진 거래
        if rows.sum() == 0:
            ch.append(np.nan)
            continue
        db = np.where(both, beta[m] - beta[a], 0.0)
        ch.append(float((Xb[rows] @ db).mean()))
    return chain(ch, months)


# ---------- R 반복임대 (Case-Shiller) ----------
def repeat_rent(d, win=24, minwin=6):
    cm = d.groupby(["cell", "ym"], observed=True)["y"].mean().reset_index().sort_values(["cell", "ym"])
    cm["ym0"] = cm.groupby("cell", observed=True)["ym"].shift(1)
    cm["y0"] = cm.groupby("cell", observed=True)["y"].shift(1)
    pr = cm.dropna(subset=["ym0"]).copy()
    pr["ym0"] = pr["ym0"].astype(int)
    pr["dy"] = pr["y"] - pr["y0"]
    months = sorted(d["ym"].unique())
    mi = {m: i for i, m in enumerate(months)}
    pr["i1"], pr["i2"] = pr["ym0"].map(mi), pr["ym"].map(mi)
    pr["gap"] = pr["i2"] - pr["i1"]
    ch = []
    for i in range(1, len(months)):
        lo = max(0, i - win + 1)
        if i - lo + 1 < minwin:
            ch.append(np.nan)
            continue
        p = pr[(pr["i1"] >= lo) & (pr["i2"] <= i)]
        if p.empty or not (p["i2"] == i).any():
            ch.append(np.nan)
            continue
        k = i - lo                                   # 창 안 달 수 − 1 (첫 달 δ=0)
        n = len(p)
        r = np.arange(n)
        A = sp.csr_matrix((np.r_[np.ones(n), -np.ones(n)], (np.r_[r, r], np.r_[p["i2"] - lo, p["i1"] - lo])), shape=(n, k + 1))[:, 1:]
        y = p["dy"].values
        b = lsqr(A, y, atol=1e-10, btol=1e-10)[0]
        res2 = (y - A @ b) ** 2
        G = np.column_stack([np.ones(n), p["gap"].values])
        ab = np.linalg.lstsq(G, res2, rcond=None)[0]
        var = np.clip(G @ ab, np.percentile(res2, 5) + 1e-6, None)
        sw = 1 / np.sqrt(var)
        b = lsqr(sp.diags(sw) @ A, y * sw, atol=1e-10, btol=1e-10)[0]
        dl = np.r_[0.0, b]
        ch.append(float(dl[k] - dl[k - 1]))
    return chain(ch, months)


def run(args):
    s, d = args
    out = {}
    for name, f in (("S_층화중위", strat_median), ("D_이중대체", double_imp), ("R_반복임대", repeat_rent)):
        out[name] = f(d)
    return s, out


def main():
    df = pd.read_pickle(os.path.join(WORK, "rent_clean.pkl"))
    df["sido"] = df["sido"].astype(str)
    df["cell"] = df["cell"].astype(str)
    jobs = [(s, df[df["sido"] == s]) for s in SIDO]
    res = {k: {} for k in ("S_층화중위", "D_이중대체", "R_반복임대")}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for s, out in ex.map(run, jobs):
            for k, (logs, nmiss) in out.items():
                fixed, j = fix_break(logs)
                res[k][s] = to_index(fixed)
                print(f"{s} {k}: 빈 달 {nmiss}, 2021.06 보정 {j:.2f}%p", flush=True)
    alt = {}
    for k, v in res.items():
        w = pd.DataFrame(v).sort_index()
        alt[k] = w
        alt[k + "_MA3"] = ma3(w)
    pd.to_pickle(alt, os.path.join(WORK, "alt_realtime.pkl"))


if __name__ == "__main__":
    main()
