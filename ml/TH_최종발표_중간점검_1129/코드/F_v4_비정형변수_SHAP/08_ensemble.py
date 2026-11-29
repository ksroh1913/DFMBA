"""F_v4 8단계: 앙상블 — 이미 돌린 모형의 예측값을 섞기 (다시 학습하지 않음, 미래 정보 없음).
대상: 실행A(실거래 X) / 실행C(+ 심리 지역차) 의 RF·ET·XGB
  E1 = RF·ET·XGB 평균
  E2 = E1과 AR(자기 흐름) 반반
  E3 = 실행A의 E1과 실행C의 E1 평균 (변수 묶음이 다른 두 모형 섞기)
출력: out/08_앙상블.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(EXP))
FA = os.path.join(ROOT, "History", "03_F_v3_실거래월세지수_11-25", "실행A_RONE예측_T1입력")
FC = os.path.join(EXP, "실행C_심리지역차")
KEY = ["task", "t", "region"]


def load(f):
    p = pd.read_csv(os.path.join(f, "analysis", "output", "모형결과_10차", "predictions_h6.csv"), encoding="utf-8-sig")
    p = p[p.W == 4]
    w = p.pivot_table(index=KEY, columns="model", values="pred").reset_index()
    meta = p.drop_duplicates(KEY)[KEY + ["y", "clim"]]
    return w.merge(meta, on=KEY)


a, c = load(FA), load(FC)
rows = []


def score(name, d, col):
    out = {"모형": name}
    r = d[d.task == "reg"].dropna(subset=[col, "y"])
    out["변화율 오차"] = round(np.abs(r.y - r[col]).mean(), 3)
    for ev, ko in (("up", "급등"), ("dn", "급락")):
        s = d[d.task == ev].dropna(subset=[col, "y"])
        y = s.y.astype(int)
        out[f"{ko} PR-AUC"] = round(average_precision_score(y, s[col]), 3)
        out[f"{ko} F1"] = round(f1_score(y, (s[col] >= s.clim).astype(int), zero_division=0), 3)
        out[f"{ko} ROC"] = round(roc_auc_score(y, s[col]), 3)
    rows.append(out)


for lab, d in (("실거래 X", a), ("실거래 X + 심리 지역차", c)):
    d["AR"] = np.where(d.task == "reg", d.get("AR(Ridge)"), d.get("AR(Logit)"))
    d["E1"] = d[["RF", "ET", "XGB"]].mean(axis=1)
    d["E2"] = (d["E1"] + d["AR"]) / 2
    for m in ("RF", "ET", "XGB"):
        score(f"{lab} · {m}", d, m)
    score(f"{lab} · E1 (RF·ET·XGB 평균)", d, "E1")
    score(f"{lab} · E2 (E1 + 자기 흐름 반반)", d, "E2")
m = a[KEY + ["y", "clim", "E1"]].merge(c[KEY + ["E1"]], on=KEY, suffixes=("_a", "_c"))
m["E3"] = (m["E1_a"] + m["E1_c"]) / 2
score("E3 (두 모형의 E1 평균)", m, "E3")
t = pd.DataFrame(rows).set_index("모형")
t.to_csv(os.path.join(EXP, "out", "08_앙상블.csv"), encoding="utf-8-sig")
pd.set_option("display.width", 220)
print(t.to_string())
