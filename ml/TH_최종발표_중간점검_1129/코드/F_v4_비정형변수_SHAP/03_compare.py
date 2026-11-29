"""F_v4 3단계: 변수 묶음별 결과 비교 (Y는 모두 R-ONE 6개월이라 숫자를 그대로 비교).
지표: 변화율 오차(MAE, 최고 트리 모형) / 급등·급락 PR-AUC·F1·ROC (PR-AUC가 가장 높은 모형 기준) — 기준: F_v3 실행A
재실행 흔들림 폭: F_v3 실행견고_A_seed1~3 + 실행A(seed 10)의 최소~최대
출력: out/03_묶음별_비교.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(EXP))
F3 = os.path.join(ROOT, "History", "03_F_v3_실거래월세지수_11-25")
RUNS = [("F_v1 중간발표", os.path.join(ROOT, "History", "01_F_v1_10차기준재현_11-04")),
        ("기준: 실거래 X 추가 (F_v3 실행A)", os.path.join(F3, "실행A_RONE예측_T1입력")),
        ("+ 규제·대출", os.path.join(EXP, "실행A_규제대출")), ("+ 실거래 시차", os.path.join(EXP, "실행B_실거래시차")),
        ("+ 심리 지역차", os.path.join(EXP, "실행C_심리지역차")), ("+ 역전세", os.path.join(EXP, "실행D_역전세")), ("+ 전체", os.path.join(EXP, "실행E_전체")),
        ("+ 유튜브 제목", os.path.join(EXP, "실행F_유튜브")), ("+ 유튜브 전국 감성만", os.path.join(EXP, "실행F2_유튜브전국")),
        ("심리 지역차 모형 · 변수 전체(55)", os.path.join(EXP, "실행C_심리지역차")),
        ("· 상위 30개만", os.path.join(EXP, "실행G_변수30")), ("· 상위 20개만", os.path.join(EXP, "실행G_변수20")), ("· 상위 10개만", os.path.join(EXP, "실행G_변수10"))]
SEEDS = [os.path.join(F3, "실행A_RONE예측_T1입력")] + [os.path.join(F3, f"실행견고_A_seed{s}") for s in (1, 2, 3)]
SEEDS_F1 = [os.path.join(ROOT, "History", "01_F_v1_10차기준재현_11-04")] + [os.path.join(F3, f"실행견고_F1_seed{s}") for s in (1, 2, 3)]


def metrics(folder):
    f = os.path.join(folder, "analysis", "output", "모형결과_10차", "predictions_h6.csv")
    if not os.path.exists(f):
        return None
    p = pd.read_csv(f, encoding="utf-8-sig")
    p = p[p.W == 4].dropna(subset=["y", "pred"])
    out = {}
    reg = p[p.task == "reg"]
    mae = {m: (g.y - g.pred).abs().mean() for m, g in reg.groupby("model") if m in ("RF", "ET", "XGB")}
    bm = min(mae, key=mae.get)
    out["변화율 오차"] = (mae[bm], bm)
    for ev, ko in (("up", "급등"), ("dn", "급락")):
        c = p[p.task == ev]
        best = None
        for m, g in c.groupby("model"):
            if m not in ("RF", "ET", "XGB", "Logit"):
                continue
            y = g.y.astype(int)
            pr = average_precision_score(y, g.pred)
            if best is None or pr > best[0]:
                best = (pr, m, f1_score(y, (g.pred >= g.clim).astype(int), zero_division=0), roc_auc_score(y, g.pred))
        out[f"{ko} PR-AUC"] = (best[0], best[1])
        out[f"{ko} F1"] = (best[2], best[1])
        out[f"{ko} ROC"] = (best[3], best[1])
    return out


rows = []
for name, f in RUNS:
    m = metrics(f)
    if m is None:
        print("아직 없음:", name)
        continue
    rows.append({"실행": name, **{k: f"{v[0]:.3f} ({v[1]})" for k, v in m.items()}})
t = pd.DataFrame(rows).set_index("실행")


def spread(folders):
    ms = [metrics(f) for f in folders]
    ms = [m for m in ms if m]
    if len(ms) < 2:
        return None
    return {k: f"{min(m[k][0] for m in ms):.3f}~{max(m[k][0] for m in ms):.3f}" for k in ms[0]}


for lab, fs in (("흔들림 폭: 실행A 난수 4개", SEEDS), ("흔들림 폭: F_v1 난수 4개", SEEDS_F1)):
    s = spread(fs)
    if s:
        t.loc[lab] = s
t.to_csv(os.path.join(EXP, "out", "03_묶음별_비교.csv"), encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(t.T.to_string())
