"""F_v4 11단계: 과적합을 감안한 점수표.
점수는 이미 '학습에 안 쓴 달'(롤링 표본 외)로 매겼으므로 학습 자료에 외워 맞히는 과적합은 걸러져 있다. 남은 위험 세 가지를 따로 잰다.
 ① 학습-평가 차이: 학습 자료에서의 성적(train) vs 평가 성적(OOS). 차이가 클수록 모형이 학습 자료를 외운 정도가 큼
 ② 여러 번 시도해 '가장 좋은 것'을 고른 효과: 우리는 X 묶음을 N개 시도했다. 효과가 전혀 없어도 난수 흔들림만으로
    N개 중 최고값은 평균보다 σ·√(2·ln N)만큼 높게 나온다(σ = 난수 4번 재실행의 표준편차). 이만큼을 개선에서 뺀 것 = '할인한 개선'
 ③ 기간 나눠 확인: 평가 기간 앞(2021~2022)과 뒤(2023~2026)에서 따로 계산해, 두 기간 모두 중간발표보다 나은가
최종 점수 = 할인한 개선이 0보다 크고(②) 두 기간 모두 나으면(③) '믿을 만함', 하나만 맞으면 '조건부', 아니면 '우연일 수 있음'
지표: 변화율 오차(ET), 급락 PR-AUC·F1(XGB), 급등 PR-AUC(RF)
출력: out/11_과적합_점수표.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(EXP))
F3 = os.path.join(ROOT, "History", "03_F_v3_실거래월세지수_11-25")
F1 = os.path.join(ROOT, "History", "01_F_v1_10차기준재현_11-04")
RUNS = [("중간발표 (기준선)", F1), ("+ 실거래 X변수", os.path.join(F3, "실행A_RONE예측_T1입력")),
        ("+ 실거래 X + 심리 지역차", os.path.join(EXP, "실행C_심리지역차")), ("+ 실거래 X + 규제·대출", os.path.join(EXP, "실행A_규제대출")),
        ("+ 실거래 X + 전체", os.path.join(EXP, "실행E_전체")), ("+ 실거래 X + 심리 · 상위 30개", os.path.join(EXP, "실행G_변수30"))]
SEEDS = [os.path.join(F3, "실행A_RONE예측_T1입력")] + [os.path.join(F3, f"실행견고_A_seed{s}") for s in (1, 2, 3)]
N_TRIED = 14          # 이번 최종발표에서 시도한 X 구성 수(실행A + F_v4 묶음 6 + 전체 + 유튜브 2 + 변수 줄이기 3 + 앙상블 1)
CASES = [("변화율 오차", "reg", "ET", "mae"), ("급락 PR-AUC", "dn", "XGB", "pr"), ("급락 F1", "dn", "XGB", "f1"), ("급등 PR-AUC", "up", "RF", "pr")]
PERIODS = {"앞 2021~22": ("2021-01", "2022-12"), "뒤 2023~26": ("2023-01", "2026-03")}


def pred(folder):
    p = pd.read_csv(os.path.join(folder, "analysis", "output", "모형결과_10차", "predictions_h6.csv"), encoding="utf-8-sig")
    return p[p.W == 4].dropna(subset=["y", "pred"])


def sc(d, kind):
    if kind == "mae":
        return np.abs(d.y - d.pred).mean()
    y = d.y.astype(int)
    if kind == "pr":
        return average_precision_score(y, d.pred)
    return f1_score(y, (d.pred >= d.clim).astype(int), zero_division=0)


def train(folder, task, model, kind):
    f = pd.read_csv(os.path.join(folder, "analysis", "output", "모형결과_10차", "fit_metrics.csv"), encoding="utf-8-sig")
    f = f[(f.W == 4) & (f.task == task) & (f.model == model)]
    if kind == "mae":
        return f.MAE_train.mean()
    if kind == "pr":
        return f.PR_AUC_train.mean()
    return np.nan


P = {n: pred(f) for n, f in RUNS}
S = [pred(f) for f in SEEDS]
sigma = {}
for name, task, model, kind in CASES:
    sigma[name] = np.std([sc(s[(s.task == task) & (s.model == model)], kind) for s in S], ddof=1)
rows = []
for name, task, model, kind in CASES:
    good = -1 if kind == "mae" else 1                                  # 오차는 작을수록 좋음
    base = P["중간발표 (기준선)"]
    b = base[(base.task == task) & (base.model == model)]
    b_all = sc(b, kind)
    b_per = {k: sc(b[(b.t >= a) & (b.t <= z)], kind) for k, (a, z) in PERIODS.items()}
    pen = sigma[name] * np.sqrt(2 * np.log(N_TRIED))
    for run, folder in RUNS:
        d = P[run][(P[run].task == task) & (P[run].model == model)]
        oos = sc(d, kind)
        tr = train(folder, task, model, kind)
        imp = (oos - b_all) * good
        per = {k: (sc(d[(d.t >= a) & (d.t <= z)], kind) - b_per[k]) * good for k, (a, z) in PERIODS.items()}
        if run == "중간발표 (기준선)":
            verdict = "기준선"
        else:
            ok2, ok3 = imp - pen > 0, all(v > 0 for v in per.values())
            verdict = "믿을 만함" if ok2 and ok3 else ("조건부" if ok2 or ok3 else "우연일 수 있음")
        rows.append({"지표": f"{name} ({model})", "구성": run, "평가 점수": round(oos, 3),
                     "학습 점수": round(tr, 3) if pd.notna(tr) else "–",
                     "학습-평가 차이": round(abs(oos - tr), 3) if pd.notna(tr) else "–",
                     "중간발표 대비 개선": round(imp, 3), "할인(여러 번 고른 효과)": round(pen, 3), "할인한 개선": round(imp - pen, 3),
                     "앞 21~22 개선": round(per["앞 2021~22"], 3), "뒤 23~26 개선": round(per["뒤 2023~26"], 3), "판정": verdict})
t = pd.DataFrame(rows)
t.to_csv(os.path.join(EXP, "out", "11_과적합_점수표.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 20)
print("난수 흔들림 σ:", {k: round(v, 4) for k, v in sigma.items()}, " 시도 수 N =", N_TRIED, " 할인 배수 √(2lnN) =", round(np.sqrt(2 * np.log(N_TRIED)), 2))
print(t.to_string(index=False))
