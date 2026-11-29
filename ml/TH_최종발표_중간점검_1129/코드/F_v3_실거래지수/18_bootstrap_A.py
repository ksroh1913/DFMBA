"""18단계: 실거래 X 효과가 우연인가 — 블록 부트스트랩 (F_v1 vs 실행A, 같은 행끼리 짝지어 비교).
평가 결정월(2021.01~2026.03)을 6개월 덩어리로 묶어 복원추출 2,000번 → 지표 차이(A − F_v1)의 95% 구간과 'A가 나은 비율'.
덩어리로 뽑는 이유: 이웃한 달은 서로 닮아 있어, 달 하나씩 뽑으면 구간이 실제보다 좁게 나옴.
출력: out/18_부트스트랩_A.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

from rentlib import EXP, OUT, ROOT

B, BLOCK, RNG = 2000, 6, np.random.default_rng(0)
F1 = os.path.join(ROOT, "History", "01_F_v1_10차기준재현_11-04")
A = os.path.join(EXP, "실행A_RONE예측_T1입력")


def load(folder):
    p = pd.read_csv(os.path.join(folder, "analysis", "output", "모형결과_10차", "predictions_h6.csv"), encoding="utf-8-sig")
    return p[p.W == 4]


a, b = load(F1), load(A)
key = ["task", "model", "t", "region"]
m = a.merge(b[key + ["pred"]], on=key, suffixes=("", "_A"))
months = np.array(sorted(m["t"].unique()))
blocks = [months[i:i + BLOCK] for i in range(0, len(months), BLOCK)]
idx = {t: g.index.values for t, g in m.groupby("t")}

CASES = [("변화율 오차(MAE)", "reg", "ET", "mae"), ("변화율 오차(MAE)", "reg", "XGB", "mae"), ("변화율 오차(MAE)", "reg", "RF", "mae"),
         ("급락 PR-AUC", "dn", "XGB", "pr"), ("급락 PR-AUC", "dn", "RF", "pr"), ("급락 PR-AUC", "dn", "ET", "pr"),
         ("급락 F1", "dn", "XGB", "f1"), ("급락 F1", "dn", "RF", "f1"),
         ("급등 PR-AUC", "up", "RF", "pr"), ("급등 PR-AUC", "up", "ET", "pr")]


def score(d, col, kind):
    if kind == "mae":
        return np.abs(d["y"] - d[col]).mean()
    y = d["y"].astype(int)
    if y.sum() == 0:
        return np.nan
    if kind == "pr":
        return average_precision_score(y, d[col])
    return f1_score(y, (d[col] >= d["clim"]).astype(int), zero_division=0)


rows = []
for name, task, model, kind in CASES:
    d = m[(m.task == task) & (m.model == model)]
    tix = {t: g.index.values for t, g in d.groupby("t")}
    base = score(d, "pred", kind), score(d, "pred_A", kind)
    diffs = []
    for _ in range(B):
        pick = RNG.integers(0, len(blocks), len(blocks))
        ii = np.concatenate([tix[t] for k in pick for t in blocks[k] if t in tix])
        s = d.loc[ii]
        diffs.append(score(s, "pred_A", kind) - score(s, "pred", kind))
    diffs = np.array(diffs)
    better = (diffs < 0).mean() if kind == "mae" else (diffs > 0).mean()
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    rows.append({"지표": name, "모형": model, "F_v1": round(base[0], 3), "A": round(base[1], 3), "차이(A−F_v1)": round(base[1] - base[0], 3),
                 "95% 구간": f"[{lo:+.3f}, {hi:+.3f}]", "A가 나은 비율%": round(better * 100, 1),
                 "판정": "확실히 나음" if (hi < 0 if kind == "mae" else lo > 0) else ("대체로 나음" if better >= 0.9 else "구분 안 됨")})
t = pd.DataFrame(rows)
t.to_csv(os.path.join(OUT, "18_부트스트랩_A.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200)
print(t.to_string(index=False))
