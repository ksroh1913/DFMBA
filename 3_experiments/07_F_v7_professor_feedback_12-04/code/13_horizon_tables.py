"""F_v7 13단계: 3·6·12개월 뒤 성적 비교표 → out/13_예측기간비교.csv
공통 평가 2021.01~2025.09. 급등·급락 = 앞으로 h개월 변화 ±1% (팀 기준 그대로) → 기간이 길수록 사건이 흔해짐(기준율 함께 표시).
변화율은 h가 길수록 숫자 자체가 커지므로 MAE 대신 0예측·AR 대비 개선율로 비교.
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE); M = os.path.dirname(EXP)  # 3_experiments
OUT = os.path.join(EXP, "analysis", "output"); F6 = os.path.join(M, "06_F_v6_sub_experiments_12-04", "analysis", "output")
END = "2025-09"
RUNS = []
for h in (3, 6, 12):
    for k, lab in (("R00", "중간발표 기준"), ("R19", "기준 + 심리, 32개 (실거래 X 없음)"), ("S15", "최종 + 심리, 32개 (실거래 X 포함)")):
        if h == 6:
            d, tag = {"R00": (OUT, "R00_Y월세RONE_X기준"), "R19": (OUT, "R19_Y월세RONE_X기준+심리_32개"), "S15": (F6, "S15_최종+심리32개")}[k]
        else:
            d, tag = OUT, f"H{h}_{k}"
        RUNS.append((h, lab, d, tag))


def one(h, d, tag):
    p = os.path.join(d, f"모형결과_10차_{tag}", f"predictions_h{h}.csv")
    if not os.path.exists(p):
        return None
    p = pd.read_csv(p, encoding="utf-8-sig")
    p = p[(p.W == 4) & (p.t >= "2021-01") & (p.t <= END)]
    w = p.pivot_table(index=["t", "region", "task"], columns="model", values="pred").reset_index()
    y = p.drop_duplicates(["t", "region", "task"]).set_index(["t", "region", "task"])[["y", "clim"]]
    w = w.join(y, on=["t", "region", "task"])
    w["E1"] = w[["RF", "ET", "XGB"]].mean(axis=1)
    ens = sorted(x for x in os.listdir(d) if x.startswith(f"앙상블_{tag}_from"))
    e = pd.read_csv(os.path.join(d, ens[0], [f for f in os.listdir(os.path.join(d, ens[0])) if f.startswith("앙상블예측")][0]), encoding="utf-8-sig")
    r = w[w.task == "reg"].merge(e[["t", "region", "E3_적응가중"]], on=["t", "region"], how="left")
    z, ar = (r.y - r.Zero).abs().mean(), (r.y - r["AR(Ridge)"]).abs().mean()
    rec = {"MAE E3": (r.y - r["E3_적응가중"]).abs().mean(), "MAE AR": ar, "MAE 0예측": z,
           "0예측 대비 개선": 1 - (r.y - r["E3_적응가중"]).abs().mean() / z, "AR 대비 개선 E3": 1 - (r.y - r["E3_적응가중"]).abs().mean() / ar,
           "AR 대비 개선 ET": 1 - (r.y - r.ET).abs().mean() / ar, "방향 적중률 E3": (np.sign(r["E3_적응가중"]) == np.sign(r.y)).mean()}
    for task, ko, m in (("up", "급등", "E1"), ("dn", "급락", "XGB")):
        c = w[w.task == task]
        yy = c.y.astype(int)
        rec[f"{ko} 기준율"] = yy.mean()
        rec[f"{ko} ROC-AUC"] = roc_auc_score(yy, c[m])
        rec[f"{ko} PR-AUC"] = average_precision_score(yy, c[m])
        rec[f"{ko} PR-AUC ÷ 기준율"] = rec[f"{ko} PR-AUC"] / yy.mean()
        rec[f"{ko} F1"] = f1_score(yy, (c[m] >= c.clim).astype(int), zero_division=0)
    return rec


rows = []
for h, lab, d, tag in RUNS:
    r = one(h, d, tag)
    if r is None:
        print("아직 없음", tag)
        continue
    rows.append({"예측 기간": f"{h}개월 뒤", "모형": lab, **r})
D = pd.DataFrame(rows)
D.to_csv(os.path.join(EXP, "out", "13_예측기간비교.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 300)
print(D.round(3).to_string(index=False))
