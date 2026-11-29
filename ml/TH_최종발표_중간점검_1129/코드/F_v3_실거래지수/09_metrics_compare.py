"""9단계: 실행별 평가지표 여러 개 비교 (예측 파일에서 다시 계산).
회귀: MAE 개선%(AR 대비), 방향 적중률(오를지·내릴지 부호를 맞힌 비율)
분류(급등·급락): 기준율, ROC-AUC(기준율과 무관, 0.5 = 찍기), PR-AUC ÷ 기준율(배수), BSS(확률 정확도, 0 = 기준율만큼), F1(임계 = 학습창 기준율)
모델: 회귀는 MAE가 가장 낮은 모델, 분류는 PR-AUC가 가장 높은 모델(RF·ET·XGB·Logit 중). 괄호 안은 AR(자기 흐름만).
출력: out/09_평가지표_비교.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

from rentlib import EXP, OUT, ROOT

RUNS = [("F_v1 R-ONE", os.path.join(ROOT, "History", "01_F_v1_10차기준재현_11-04"), 6),
        ("A R-ONE+실거래X", os.path.join(EXP, "실행A_RONE예측_T1입력"), 6),
        ("B 실거래", os.path.join(EXP, "실행B_T1예측"), 6),
        ("B2 실거래 3개월평균", os.path.join(EXP, "실행B2_T1예측_MA3"), 6),
        ("B3 실거래 12개월", os.path.join(EXP, "실행B3_T1예측_12개월"), 12),
        ("B4 실거래 3개월평균 12개월", os.path.join(EXP, "실행B4_T1예측_MA3_12개월"), 12),
        ("C 반복임대", os.path.join(EXP, "실행C_반복임대"), 6),
        ("C2 반복임대 3개월평균", os.path.join(EXP, "실행C2_반복임대_MA3"), 6),
        ("D2 층화중위 3개월평균", os.path.join(EXP, "실행D2_층화중위_MA3"), 6),
        ("E2 이중대체 3개월평균", os.path.join(EXP, "실행E2_이중대체_MA3"), 6),
        ("F 확산Y", os.path.join(EXP, "실행F_확산Y"), 6),
        ("G 국면Y 실거래(급등=저점·급락=고점, MAE 무의미)", os.path.join(EXP, "실행G_국면Y_T1"), 12),
        ("G0 국면Y R-ONE(같은 정의)", os.path.join(EXP, "실행G0_국면Y_RONE"), 12),
        ("F 견고: 오름 기준 +1%", os.path.join(EXP, "실행F_견고_오름1pct"), 6),
        ("F 견고: 3개월 창", os.path.join(EXP, "실행F_견고_3개월창"), 3),
        ("G 견고: 짧은 주기", os.path.join(EXP, "실행G_견고_짧은주기"), 12),
        ("G 견고: 반복임대 지수", os.path.join(EXP, "실행G_견고_반복임대"), 12)]


def clf_metrics(g):
    y, p = g["y"].astype(int).values, g["pred"].values
    bs, bc = brier_score_loss(y, p), brier_score_loss(y, g["clim"].values)
    return {"ROC": roc_auc_score(y, p), "PR": average_precision_score(y, p), "BSS": 1 - bs / bc,
            "F1": f1_score(y, (p >= g["clim"].values).astype(int), zero_division=0), "rate": y.mean()}


rows = []
for name, folder, h in RUNS:
    p = pd.read_csv(os.path.join(folder, "analysis", "output", "모형결과_10차", f"predictions_h{h}.csv"), encoding="utf-8-sig")
    p = p[p.W == 4].dropna(subset=["y", "pred"])
    row = {"실행": name}
    reg = p[p.task == "reg"]
    mae = reg.groupby("model").apply(lambda g: (g.y - g.pred).abs().mean())
    hit = reg.groupby("model").apply(lambda g: (np.sign(g.y) == np.sign(g.pred)).mean() * 100)
    best = mae[["RF", "ET", "XGB"]].idxmin()
    row["MAE 개선%"] = f"{(mae['AR(Ridge)'] - mae[best]) / mae['AR(Ridge)'] * 100:+.0f}"
    row["방향 적중%"] = f"{hit[best]:.0f} ({hit['AR(Ridge)']:.0f})"
    for ev, ko in (("up", "급등"), ("dn", "급락")):
        c = p[p.task == ev]
        ms = {m: clf_metrics(g) for m, g in c.groupby("model") if m in ("AR(Logit)", "RF", "ET", "XGB", "Logit")}
        bm = max([m for m in ms if m != "AR(Logit)"], key=lambda m: ms[m]["PR"])
        b, a = ms[bm], ms["AR(Logit)"]
        row[f"{ko} 기준율%"] = f"{b['rate'] * 100:.0f}"
        row[f"{ko} ROC-AUC"] = f"{b['ROC']:.2f} ({a['ROC']:.2f})"
        row[f"{ko} PR배수"] = f"{b['PR'] / b['rate']:.1f} ({a['PR'] / a['rate']:.1f})"
        row[f"{ko} BSS"] = f"{b['BSS']:.2f} ({a['BSS']:.2f})"
        row[f"{ko} F1"] = f"{b['F1']:.2f} ({a['F1']:.2f})"
    rows.append(row)
t = pd.DataFrame(rows).set_index("실행")
t.to_csv(os.path.join(OUT, "09_평가지표_비교.csv"), encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(t.T.to_string())
