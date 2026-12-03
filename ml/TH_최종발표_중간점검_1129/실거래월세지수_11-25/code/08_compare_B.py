"""8단계: Y가 서로 다른 실행(F_v1·A = R-ONE, B~B4 = T1)을 '자기 흐름(AR) 대비 얼마나 나아졌나'로 비교.
Y마다 크기가 달라 MAE를 그대로 비교할 수 없으므로:
  MAE 개선% = (AR MAE − 최고 모형 MAE) ÷ AR MAE × 100   (+면 경제변수가 도움)
  PR-AUC 향상 = 최고 모형 − 기준율(양성비율) / AR 대비 차이
출력: out/08_실행비교.csv
"""
import os

import pandas as pd

from rentlib import EXP, OUT, ROOT

RUNS = [("F_v1 (Y=R-ONE 6개월)", os.path.join(ROOT, "History", "01_F_v1_10차기준재현_11-04"), 6),
        ("A (Y=R-ONE 6개월, X+T1)", os.path.join(EXP, "실행A_RONE예측_T1입력"), 6),
        ("B (Y=T1 6개월)", os.path.join(EXP, "실행B_T1예측"), 6),
        ("B2 (Y=T1 MA3 6개월)", os.path.join(EXP, "실행B2_T1예측_MA3"), 6),
        ("B3 (Y=T1 12개월)", os.path.join(EXP, "실행B3_T1예측_12개월"), 12),
        ("B4 (Y=T1 MA3 12개월)", os.path.join(EXP, "실행B4_T1예측_MA3_12개월"), 12)]
TREES = ["RF", "ET", "XGB"]
rows = []
for name, folder, h in RUNS:
    f = os.path.join(folder, "analysis", "output", "모형결과_10차", "metrics_summary.csv")
    if not os.path.exists(f):
        print("아직 없음:", name)
        continue
    m = pd.read_csv(f, encoding="utf-8-sig")
    m = m[(m.h == h) & (m.W == 4)].set_index(["task", "model"])
    reg = m.loc["reg"]
    best = reg.loc[TREES, "MAE"].idxmin()
    row = {"실행": name, "평가행": int(reg.loc["AR(Ridge)", "n"]), "0예측 MAE": reg.loc["Zero", "MAE"], "AR MAE": reg.loc["AR(Ridge)", "MAE"],
           "최고 MAE": reg.loc[best, "MAE"], "최고모형": best}
    row["MAE 개선%(AR 대비)"] = (row["AR MAE"] - row["최고 MAE"]) / row["AR MAE"] * 100
    for ev, ko in (("up", "급등"), ("dn", "급락")):
        c = m.loc[ev]
        bm = c.loc[TREES + ["Logit"], "PR_AUC"].idxmax()
        row[f"{ko} 비율%"] = c.loc["Clim", "양성비율"] * 100
        row[f"{ko} AR"] = c.loc["AR(Logit)", "PR_AUC"]
        row[f"{ko} 최고"] = c.loc[bm, "PR_AUC"]
        row[f"{ko} 최고모형"] = bm
    rows.append(row)
t = pd.DataFrame(rows).set_index("실행").round(3)
t.to_csv(os.path.join(OUT, "08_실행비교.csv"), encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(t.T.to_string())
