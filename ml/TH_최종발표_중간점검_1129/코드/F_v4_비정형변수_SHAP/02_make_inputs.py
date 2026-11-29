"""F_v4 2단계: 변수 묶음별 입력표. 기준 = F_v3 실행A (Y = R-ONE, X = 10차 + 실거래 T1 past1·3·6).
실행A 규제·대출(G1) / 실행B 실거래 시차(G2) / 실행C 심리 지역차(G3) / 실행D 역전세(G4) / 실행E 전체
"""
import os
import shutil

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(EXP))
F3 = os.path.join(ROOT, "History", "03_F_v3_실거래월세지수_11-25")
base = pd.read_csv(os.path.join(F3, "실행A_RONE예측_T1입력", "analysis", "output", "모형입력표_10차_values.csv"), encoding="utf-8-sig")
P = pd.PeriodIndex(base["결정월"], freq="M")
feat = pd.read_pickle(os.path.join(EXP, "work", "features.pkl"))
GROUPS = {"G1": ["REG_규제비중", "REG_투기과열비중", "REG_국면", "REG_규제비중_Δ6", "REG_실효LTV"],
          "G2": ["T1_lag2_3", "T1_past12"], "G3": ["SENT_소비심리_지역차", "SENT_매매수급_지역차"], "G4": ["JS_역전세비율"]}
RUNS = {"실행A_규제대출": ["G1"], "실행B_실거래시차": ["G2"], "실행C_심리지역차": ["G3"], "실행D_역전세": ["G4"], "실행E_전체": ["G1", "G2", "G3", "G4"]}


def col(name):
    w = feat[name]
    return [w.at[p, r] if (p in w.index and r in w.columns) else float("nan") for p, r in zip(P, base["region"])]


for run, gs in RUNS.items():
    b = base.copy()
    for g in gs:
        for v in GROUPS[g]:
            b[v] = col(v)
    d = os.path.join(EXP, run, "analysis", "output")
    os.makedirs(d, exist_ok=True)
    b.to_csv(os.path.join(d, "모형입력표_10차_values.csv"), index=False, encoding="utf-8-sig")
    shutil.copy2(os.path.join(F3, "code", "rolling_models_v3.py"), os.path.join(EXP, run, "analysis", "rolling_models.py"))
    ev = b[(P >= pd.Period("2021-01", "M")) & b["G6"].notna()]
    new = [v for g in gs for v in GROUPS[g]]
    print(run, b.shape, "평가 기간 결측%:", {v: round(ev[v].isna().mean() * 100, 1) for v in new})
