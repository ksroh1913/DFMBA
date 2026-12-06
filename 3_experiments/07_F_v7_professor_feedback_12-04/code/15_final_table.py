"""F_v7 15단계: 발표용 최종 성적표 (같은 평가 기간 2021.01~2026.02, 4년 창, 6개월 뒤, ±1%).
기준 모델(AR: 과거 월세 흐름만) · 중간발표 입력(R00) · 최종 모형(R19) · 보완 모형(R19 + 실거래 X = F_v6 S15를 같은 기간으로 다시 채점) 등.
변화율 = E3 적응가중 앙상블(참고 ET), 급등 = E1 트리 평균, 급락 = XGB. F1은 학습창 기준율 이상이면 경보.
출력: out/15_최종성적표.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE); M = os.path.dirname(EXP)  # 3_experiments
OUT = os.path.join(EXP, "analysis", "output"); F6 = os.path.join(M, "06_F_v6_sub_experiments_12-04", "analysis", "output")
END = "2026-02"
RUNS = [("중간발표 입력 (경제변수 47)", OUT, "R00_Y월세RONE_X기준"),
        ("최종: 32개 정리 + 심리 지역차 (실거래 X 없음)", OUT, "R19_Y월세RONE_X기준+심리_32개"),
        ("최종 + 정책지수 3열", OUT, "R18_Y월세RONE_X기준+정책+심리_32개"),
        ("최종 + 네이버 검색량 4열", OUT, "R24_Y월세RONE_X기준+심리+네이버_32개"),
        ("보완: 최종 + 정책 3열 + 실거래 X (= F_v6 S15)", F6, "S15_최종+심리32개"),
        ("참고: 중간발표 입력 + 실거래 X", OUT, "R20_X원실거래")]


def ens_file(d, tag):
    c = sorted(x for x in os.listdir(d) if x.startswith(f"앙상블_{tag}_from"))
    c = [x for x in c if x.endswith("to202602")] or c   # 같은 기간 판이 있으면 그것, 없으면(예: F_v6) 긴 판 → 아래에서 기간을 잘라 씀
    f = [x for x in os.listdir(os.path.join(d, c[0])) if x.startswith("앙상블예측")][0]
    return os.path.join(d, c[0], f)


def score(d, tag):
    p = pd.read_csv(os.path.join(d, f"모형결과_10차_{tag}", "predictions_h6.csv"), encoding="utf-8-sig")
    p = p[(p.W == 4) & (p.t >= "2021-01") & (p.t <= END)]
    w = p.pivot_table(index=["t", "region", "task"], columns="model", values="pred").reset_index()
    y = p.drop_duplicates(["t", "region", "task"]).set_index(["t", "region", "task"])[["y", "clim"]]
    w = w.join(y, on=["t", "region", "task"])
    w["E1"] = w[["RF", "ET", "XGB"]].mean(axis=1)
    e = pd.read_csv(ens_file(d, tag), encoding="utf-8-sig")
    r = w[w.task == "reg"].merge(e[["t", "region", "E3_적응가중"]], on=["t", "region"], how="left")
    ae = lambda c: (r.y - r[c]).abs().mean()   # noqa: E731
    rec = {"n": len(r), "MAE 0예측": ae("Zero"), "MAE 기준(AR)": ae("AR(Ridge)"), "MAE ET": ae("ET"), "MAE E3": ae("E3_적응가중"),
           "방향 적중 E3": (np.sign(r["E3_적응가중"]) == np.sign(r.y)).mean(), "방향 적중 AR": (np.sign(r["AR(Ridge)"]) == np.sign(r.y)).mean()}
    for task, ko, m in (("up", "급등", "E1"), ("dn", "급락", "XGB")):
        c = w[w.task == task]
        yy = c.y.astype(int)
        rec[f"{ko} 기준율"] = yy.mean()
        for mm, lab in ((m, "모형"), ("AR(Logit)", "기준")):
            rec[f"{ko} PR-AUC {lab}"] = average_precision_score(yy, c[mm])
            rec[f"{ko} ROC-AUC {lab}"] = roc_auc_score(yy, c[mm])
            rec[f"{ko} F1 {lab}"] = f1_score(yy, (c[mm] >= c.clim).astype(int), zero_division=0)
            rec[f"{ko} BSS {lab}"] = 1 - brier_score_loss(yy, c[mm].clip(0, 1)) / brier_score_loss(yy, c.clim)
    return rec


rows = [{"모형": lab, **score(d, tag)} for lab, d, tag in RUNS]
D = pd.DataFrame(rows)
D.to_csv(os.path.join(EXP, "out", "15_최종성적표.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 300)
print(D.round(3).T.to_string())
