"""F_v4 9단계: 변수 줄이기 — 평가 기간 정보 없이 고르기.
기준 입력 = 실행C(중간발표 변수 + 실거래 X변수 + 심리 지역차). 결정월 ≤ 2020-06 행(정답이 평가 시작 전에 확정)만으로
XGB를 과제별(변화율·급등·급락) 학습 → 내장 TreeSHAP 평균 |기여| 몫 → 세 과제 평균 몫으로 순위.
모멘텀(past1·3·6)은 기준 모형(AR) 비교를 위해 항상 남김. 지역 더미는 모형이 자동으로 붙임.
상위 K = 10, 20, 30개만 남긴 입력표 → 실행G_변수10 / G_변수20 / G_변수30
출력: out/09_변수순위_2020이전.csv
"""
import importlib.util
import os
import shutil

import numpy as np
import pandas as pd
import xgboost as xgb

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
SRC = os.path.join(EXP, "실행C_심리지역차")
spec = importlib.util.spec_from_file_location("rm", os.path.join(SRC, "analysis", "rolling_models.py"))
rm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rm)
df, X, feats, expl = rm.load("2021-01")
fs = feats["full"]
tr = (df["결정월"] <= pd.Period("2020-06", "M")).values & df["G6"].notna().values
share = {}
for task in ("reg", "up", "dn"):
    y = df.loc[tr, "G6"].values
    if task == "up":
        y = (y >= 1).astype(int)
    if task == "dn":
        y = (y <= -1).astype(int)
    m = rm.models_for("reg" if task == "reg" else "clf", False)["XGB"][1]().fit(X.loc[tr, fs].values, y)
    imp, est = m.steps[0][1], m.steps[-1][1]
    cb = est.get_booster().predict(xgb.DMatrix(imp.transform(X.loc[tr, fs].values)), pred_contribs=True)[:, :-1]
    a = np.abs(cb).mean(axis=0)
    share[task] = pd.Series(a / a.sum() * 100, index=fs)
r = pd.DataFrame(share)
r["평균몫%"] = r.mean(axis=1)
r = r[~r.index.str.startswith("R_")].sort_values("평균몫%", ascending=False)       # 지역 더미는 순위에서 제외(항상 들어감)
r["순위"] = range(1, len(r) + 1)
r.round(2).to_csv(os.path.join(EXP, "out", "09_변수순위_2020이전.csv"), encoding="utf-8-sig")
print(f"학습 행 {tr.sum()} (결정월 ≤ 2020-06), 후보 변수 {len(r)}개")
print(r.head(30).round(2).to_string())

base = pd.read_csv(os.path.join(SRC, "analysis", "output", "모형입력표_10차_values.csv"), encoding="utf-8-sig")
meta, cand = list(base.columns[:11]), list(base.columns[11:])
for K in (10, 20, 30):
    keep = [c for c in r.index if c in cand and c not in ("past1", "past3", "past6")][:K]
    b = base[meta + keep]
    d = os.path.join(EXP, f"실행G_변수{K}", "analysis", "output")
    os.makedirs(d, exist_ok=True)
    b.to_csv(os.path.join(d, "모형입력표_10차_values.csv"), index=False, encoding="utf-8-sig")
    shutil.copy2(os.path.join(SRC, "analysis", "rolling_models.py"), os.path.join(EXP, f"실행G_변수{K}", "analysis", "rolling_models.py"))
    print(f"K={K}: 남긴 변수 {len(keep)}개 (+ past1·3·6 + 지역 더미)")
