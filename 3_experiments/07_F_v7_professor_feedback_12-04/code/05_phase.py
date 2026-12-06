"""F_v7 5단계: 어느 국면·지역에서 잘 됐고, 어디서 안 됐나 (교수님 의견).
대상: R-ONE 월세 Y의 주요 모형(F_v6 S00 중간발표 기준, S10 최종 모형, S15 최종 + 심리 32개).
     F_v7 결과가 있으면 Y=실거래(원지수·STL 계절조정 등)도 같은 표로.
국면(결정월 기준): 상승기 21.01~22.06 / 하락기 22.07~23.06 / 재상승기 23.07~26.02.
지표: 변화율 MAE(AR 대비 개선율), 급락·급등 PR-AUC(사건 5건 이상일 때만), 경보 적중(확률 상위 = 사건 비율만큼 경보했을 때 맞힌 비율).
출력: out/05_국면별.csv, out/05_시도별.csv, out/05_전국흐름.csv (그림용)
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
M = os.path.dirname(EXP)  # 3_experiments
F6 = os.path.join(M, "06_F_v6_sub_experiments_12-04", "analysis", "output")
F7 = os.path.join(EXP, "analysis", "output")
RES = os.path.join(EXP, "out")
PH = {"상승기 21.01~22.06": ("2021-01", "2022-06"), "하락기 22.07~23.06": ("2022-07", "2023-06"),
      "재상승기 23.07~26.02": ("2023-07", "2026-02"), "전체 21.01~26.02": ("2021-01", "2026-02")}
RUNS = [("R-ONE · S00 중간발표 기준", F6, "S00_기준_중간발표", "202603"),
        ("R-ONE · S10 최종 모형", F6, "S10_최종_실거래X+정책둘다", "202603"),
        ("R-ONE · S15 최종 + 심리 32개", F6, "S15_최종+심리32개", "202603")]
for lab, tag in (("R-ONE · R00 중간발표 입력", "R00_Y월세RONE_X기준"), ("R-ONE · R19 최종 (기준 32개 + 심리, 실거래 X 없음)", "R19_Y월세RONE_X기준+심리_32개"),
                 ("R-ONE · R18 실거래 X 없이 (기준 + 정책 + 심리, 32개)", "R18_Y월세RONE_X기준+정책+심리_32개"), ("실거래 · Y10 원지수", "Y10_원지수"), ("실거래 · Y11 STL 계절조정", "Y11_STL계절조정"),
                 ("실거래 · Y13 STL 계절조정 + 3개월 평균", "Y13_STL계절조정+3개월평균"), ("실거래 · Y16 목표만 양쪽 STL 추세", "Y16_목표만양쪽STL추세"), ("실거래 · Y22 원지수 12개월 평균", "Y22_원지수12개월평균"), ("실거래 · Y24 STL 계절조정 + 6개월 평균", "Y24_STL계절조정+6개월평균"),
                 ("매매 · M01 기준", "M01_Y매매_X기준"), ("매매 · M02 기준 + 새 정책", "M02_Y매매_X기준+새정책")):
    RUNS.append((lab, F7, tag, "202602"))


def load(d, tag, end):
    p = os.path.join(d, f"앙상블_{tag}_from202101_to{end}", "앙상블예측_h6_W4.csv")
    return pd.read_csv(p, encoding="utf-8-sig") if os.path.exists(p) else None


def hit(y, p):
    k = int(y.sum())
    if k == 0:
        return np.nan
    top = np.argsort(-p.values)[:k]
    return float(y.values[top].mean())


ph_rows, rg_rows, nat = [], [], []
for lab, d, tag, end in RUNS:
    e = load(d, tag, end)
    if e is None:
        print("없음(아직 실행 전):", lab)
        continue
    e = e[e.t <= "2026-02"]
    for pn, (a, b) in PH.items():
        x = e[(e.t >= a) & (e.t <= b)]
        rec = {"모형": lab, "국면": pn, "N": len(x), "MAE AR": (x.y - x["AR(Ridge)"]).abs().mean()}
        for m in ("ET", "E2_트리+추세", "E3_적응가중"):
            rec[f"MAE {m.split('_')[0]}"] = (x.y - x[m]).abs().mean()
        rec["AR 대비 개선율 E3"] = 1 - rec["MAE E3"] / rec["MAE AR"]
        for ev, pc in (("up", "Pup_E1"), ("dn", "Pdn_XGB")):
            yy = x[f"y_{ev}"]
            n = int(yy.sum())
            rec[f"{'급등' if ev == 'up' else '급락'} 사건 수"] = n
            ok = 5 <= n < len(x)
            rec[f"{'급등' if ev == 'up' else '급락'} PR-AUC"] = average_precision_score(yy, x[pc]) if ok else np.nan
            rec[f"{'급등' if ev == 'up' else '급락'} 기준율"] = yy.mean()
            rec[f"{'급등' if ev == 'up' else '급락'} 경보 적중"] = hit(yy, x[pc]) if ok else np.nan
        ph_rows.append(rec)
    for g, x in e.groupby("region"):
        rec = {"모형": lab, "시도": g, "MAE AR": (x.y - x["AR(Ridge)"]).abs().mean(), "MAE E3": (x.y - x["E3_적응가중"]).abs().mean()}
        rec["AR 대비 개선율 E3"] = 1 - rec["MAE E3"] / rec["MAE AR"]
        n = int(x.y_dn.sum())
        rec["급락 사건 수"] = n
        rec["급락 PR-AUC"] = average_precision_score(x.y_dn, x.Pdn_XGB) if 3 <= n < len(x) else np.nan
        rg_rows.append(rec)
    g = e.groupby("t").agg(y=("y", "mean"), E3=("E3_적응가중", "mean"), AR=("AR(Ridge)", "mean"), Pdn=("Pdn_XGB", "mean"),
                           Pup=("Pup_E1", "mean"), dn=("y_dn", "mean"), up=("y_up", "mean")).reset_index()
    g.insert(0, "모형", lab)
    nat.append(g)
P = pd.DataFrame(ph_rows)
R = pd.DataFrame(rg_rows)
P.to_csv(os.path.join(RES, "05_국면별.csv"), index=False, encoding="utf-8-sig")
R.to_csv(os.path.join(RES, "05_시도별.csv"), index=False, encoding="utf-8-sig")
pd.concat(nat).to_csv(os.path.join(RES, "05_전국흐름.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(P[["모형", "국면", "MAE AR", "MAE E3", "AR 대비 개선율 E3", "급락 사건 수", "급락 PR-AUC", "급락 경보 적중", "급등 사건 수", "급등 PR-AUC"]].round(3).to_string(index=False))
print(R[R.모형.str.startswith("R-ONE · S15")].sort_values("AR 대비 개선율 E3").round(3).to_string(index=False))
