"""F_v7 4단계: 실행 결과를 지표 표로 → out/04_long.csv, out/04_성적표.xlsx
지표 계산은 F_v6 03_tables.py 와 같은 방식(F1 = 학습 기준율 이상이면 경보). 평가 2021.01~2026.02.
급등·급락 기준은 Y마다 다름(out/02_급등급락기준.json): R-ONE ±1%와 같은 사건 비율이 되게 정함.
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
OUT = os.path.join(EXP, "analysis", "output")
RES = os.path.join(EXP, "out")
NAME = {"R00_Y월세RONE_X기준": "R00 Y = R-ONE 월세 (참고, ±1%)",
        "Y10_원지수": "Y10 실거래 원지수 (스무딩 없음)",
        "Y11_STL계절조정": "Y11 실거래 STL 계절조정",
        "Y12_달평균계절조정": "Y12 실거래 달 평균 계절조정",
        "Y13_STL계절조정+3개월평균": "Y13 실거래 STL 계절조정 + 3개월 평균",
        "Y14_상태공간추세계절": "Y14 실거래 상태공간(추세 + 계절)",
        "Y16_목표만양쪽STL추세": "Y16 실거래 목표만 양쪽 STL 추세",
        "Y20_원지수3개월평균": "Y20 실거래 원지수 3개월 평균",
        "Y21_원지수6개월평균": "Y21 실거래 원지수 6개월 평균",
        "Y22_원지수12개월평균": "Y22 실거래 원지수 12개월 평균",
        "Y23_STL계절조정+2개월평균": "Y23 실거래 STL 계절조정 + 2개월 평균",
        "Y24_STL계절조정+6개월평균": "Y24 실거래 STL 계절조정 + 6개월 평균",
        "Y25_STL계절조정+지수평활": "Y25 실거래 STL 계절조정 + 지수평활",
        "Y26_STL계절조정+HP필터": "Y26 실거래 STL 계절조정 + HP 필터",
        "Y27_STL계절조정+칼만로컬레벨": "Y27 실거래 STL 계절조정 + 칼만 로컬 레벨",
        "R04_Y월세RONE_X기준+새정책": "R04 Y = R-ONE 월세, + 새 정책",
        "R20_X원실거래": "R20 Y = R-ONE, X + 실거래 원지수 (= S01)",
        "R21_X실거래STL계절조정": "R21 Y = R-ONE, X + 실거래 STL 계절조정",
        "R22_X실거래계절조정3개월평균": "R22 Y = R-ONE, X + 실거래 계절조정 3개월 평균",
        "R23_X실거래12개월평균": "R23 Y = R-ONE, X + 실거래 12개월 평균",
        "R18_Y월세RONE_X기준+정책+심리_32개": "R18 Y = R-ONE 월세, 기준 + 새 정책 + 심리, 32개 (실거래 X 없음)",
        "R19_Y월세RONE_X기준+심리_32개": "R19 Y = R-ONE 월세, 기준 + 심리, 32개 (실거래 X 없음)",
        "R24_Y월세RONE_X기준+심리+네이버_32개": "R24 Y = R-ONE 월세, R19 + 네이버 검색량 4열",
        "M01_Y매매_X기준": "M01 Y = 매매지수",
        "M02_Y매매_X기준+새정책": "M02 Y = 매매지수, + 새 정책"}
REGM = ["Zero", "AR(Ridge)", "Mom1(h×past1)", "RF", "ET", "XGB", "E1", "E2", "E3"]
REGL = {"Zero": "0예측", "AR(Ridge)": "AR", "Mom1(h×past1)": "단순추세", "RF": "RF", "ET": "ET", "XGB": "XGB", "E1": "E1 트리평균", "E2": "E2 트리+추세", "E3": "E3 적응가중"}
CLSM = ["Clim", "AR(Logit)", "RF", "ET", "XGB", "E1"]
CLSL = {"Clim": "기준율", "AR(Logit)": "AR", "RF": "RF", "ET": "ET", "XGB": "XGB", "E1": "E1 트리평균"}
PERIODS = {"전체 21.01~26.02": ("2021-01", "2026-02"), "상승기 21.01~22.06": ("2021-01", "2022-06"),
           "하락기 22.07~23.06": ("2022-07", "2023-06"), "재상승기 23.07~26.02": ("2023-07", "2026-02")}


def load(tag):
    p = pd.read_csv(os.path.join(OUT, f"모형결과_10차_{tag}", "predictions_h6.csv"), encoding="utf-8-sig")
    p = p[(p.W == 4) & (p.t >= "2021-01") & (p.t <= "2026-02")]
    w = p.pivot_table(index=["t", "region", "task"], columns="model", values="pred").reset_index()
    y = p.drop_duplicates(["t", "region", "task"]).set_index(["t", "region", "task"])[["y", "clim"]]
    w = w.join(y, on=["t", "region", "task"])
    w["E1"] = w[["RF", "ET", "XGB"]].mean(axis=1)
    w["E2"] = 0.5 * w["E1"] + 0.5 * w["Mom1(h×past1)"]
    ens = [d for d in os.listdir(OUT) if d.startswith(f"앙상블_{tag}_from") and d.endswith("to202602")]   # 평가 끝 2026-02 판 (13단계의 2025-09 판과 구분)
    if ens:
        e = pd.read_csv(os.path.join(OUT, ens[0], "앙상블예측_h6_W4.csv"), encoding="utf-8-sig")[["t", "region", "E3_적응가중"]]
        w = w.merge(e.assign(task="reg").rename(columns={"E3_적응가중": "E3"}), on=["t", "region", "task"], how="left")
    return w.dropna(subset=["y"])


def scores(w):
    rows = []
    r = w[w.task == "reg"]
    for m in REGM:
        if m not in r or r[m].isna().all():
            continue
        e = r.y - r[m]
        rows += [("변화율", REGL[m], "MAE", e.abs().mean()), ("변화율", REGL[m], "방향 적중률", (np.sign(r[m]) == np.sign(r.y)).mean())]
    z = (r.y - r["Zero"]).abs().mean()
    a = (r.y - r["AR(Ridge)"]).abs().mean()
    for m in ("ET", "E3"):
        mm = (r.y - r[m]).abs().mean()
        rows += [("변화율", REGL[m], "0예측 대비 개선율", 1 - mm / z), ("변화율", REGL[m], "AR 대비 개선율", 1 - mm / a)]
    for task, ko in (("up", "급등"), ("dn", "급락")):
        c = w[w.task == task]
        y = c.y.astype(int)
        if y.sum() == 0:
            continue
        brc = np.mean((c.clim - y) ** 2)
        for m in CLSM:
            p = c[m]
            al = (p >= c.clim).astype(int)
            br = np.mean((p - y) ** 2)
            rows += [(ko, CLSL[m], "PR-AUC", average_precision_score(y, p) if m != "Clim" else y.mean()),
                     (ko, CLSL[m], "ROC-AUC", roc_auc_score(y, p) if p.nunique() > 1 else 0.5),
                     (ko, CLSL[m], "F1", f1_score(y, al, zero_division=0)), (ko, CLSL[m], "정밀도", precision_score(y, al, zero_division=0)),
                     (ko, CLSL[m], "재현율", recall_score(y, al, zero_division=0)), (ko, CLSL[m], "BSS", 1 - br / brc)]
        rows.append((ko, "(사건)", "사건 수", int(y.sum())))
    return rows


thr = json.load(open(os.path.join(RES, "02_급등급락기준.json"), encoding="utf-8"))
long = []
for tag, nm in NAME.items():
    if not os.path.exists(os.path.join(OUT, f"모형결과_10차_{tag}", "predictions_h6.csv")):
        print("아직 없음:", tag)
        continue
    w = load(tag)
    for pn, (a, z) in PERIODS.items():
        for task, m, met, v in scores(w[(w.t >= a) & (w.t <= z)]):
            long.append({"실험": nm, "기간": pn, "과제": task, "모형": m, "지표": met, "값": v})
L = pd.DataFrame(long)
L.to_csv(os.path.join(RES, "04_long.csv"), index=False, encoding="utf-8-sig")

KEY = [("변화율", "E3 적응가중", "0예측 대비 개선율"), ("변화율", "E3 적응가중", "AR 대비 개선율"), ("변화율", "ET", "AR 대비 개선율"),
       ("변화율", "E3 적응가중", "방향 적중률"),
       ("급등", "E1 트리평균", "ROC-AUC"), ("급등", "E1 트리평균", "PR-AUC"), ("급등", "기준율", "PR-AUC"), ("급등", "E1 트리평균", "F1"),
       ("급락", "XGB", "ROC-AUC"), ("급락", "XGB", "PR-AUC"), ("급락", "기준율", "PR-AUC"), ("급락", "XGB", "F1"), ("급락", "XGB", "BSS")]
A = L[L.기간 == "전체 21.01~26.02"]
K = pd.DataFrame({f"{t} {m} {k}": A[(A.과제 == t) & (A.모형 == m) & (A.지표 == k)].set_index("실험")["값"] for t, m, k in KEY})
K = K.loc[[n for n in NAME.values() if n in K.index]]
K.insert(0, "급등·급락 기준", [f"{thr[t]['up']:+.2f} / {thr[t]['dn']:+.2f}" if not t.startswith("R") else "+1.00 / -1.00"
                         for t, n in NAME.items() if n in K.index])
K.to_csv(os.path.join(RES, "04_핵심지표.csv"), encoding="utf-8-sig")
with pd.ExcelWriter(os.path.join(RES, "04_성적표.xlsx")) as xw:
    K.round(3).to_excel(xw, sheet_name="핵심지표")
    L.pivot_table(index=["실험", "기간"], columns=["과제", "모형", "지표"], values="값", sort=False).round(3).to_excel(xw, sheet_name="전체")
pd.set_option("display.width", 300)
print(K.round(3).to_string())
