"""F_v7 16단계: 최종 모형(R19)의 동인 단위 정확 Shapley (F_v4 13단계 A 방법을 최종 모형에 적용).

왜 이 방법인가 (발표 18쪽):
- '선수' = 동인 8개. 변수 하나하나가 아니라 동인 묶음을 통째로 넣고 빼므로, 같은 동인 안에서 서로 닮은 변수끼리 기여를 나눠 갖는 문제가 없다.
- 월세 자체 흐름(past1·3·6)과 매매·전세 가격(③)을 따로 선수로 두어, 나머지 경제 동인(수요·공급·임대수급·심리·금리대출거시)의 몫을 깨끗하게 본다.
- 2^8 = 256개 조합을 모두 계산하므로 조합 근사가 없다(배경 30행 기준으로 정확). 빠진 동인은 그 달 학습창에서 뽑은 배경 30행 값으로 묶음째 바꾼다(개입형).
- 평가와 같은 학습(같은 창·같은 행 순서·같은 난수)으로 다시 맞춘 모형을 설명한다 (12-04 점검: 급락 예측 차 최대 2.6e-05, 급등·변화율 0):
  변화율 = E1(RF·ET·XGB 평균, %p) · 급등 = E1 확률(%p) · 급락 = XGB 확률(%p).
  (변화율 최종 E3는 트리 모형들의 가중 평균이라 경제 동인 해석은 E1로 본다.)
평가와 똑같이 결정월마다 직전 4년(정답이 확정된 행)으로 다시 학습 → 그 달 17개 시도 예측을 설명. 기간 2021.01~2026.02.
출력: results/shap/driver_shapley_long.csv, driver_share.csv, driver_by_regime.csv, crash_monthly_decomp.csv, shap_check.csv
"""
import importlib.util
import itertools
import math
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
OUT = os.path.join(EXP, "results", "shap"); os.makedirs(OUT, exist_ok=True)
spec = importlib.util.spec_from_file_location("rm", os.path.join(EXP, "2_model", "rolling_models.py"))
rm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rm)

D1 = ("V009", "V010", "V011", "V012", "V013", "V015", "V017", "V074")
D2 = ("V021", "V022", "V023", "V024", "V038", "V072", "V077")
D3 = ("V002", "V003", "V004", "V007", "V026", "V031", "V036")
D4 = ("V005", "V006", "V032", "V035")
D5 = ("V037", "V061")
N1, N2, N3, N4, N5, N6 = "① 임차수요", "② 주택공급", "③ 매매·전세 가격", "④ 임대시장 수급", "⑤ 시장심리", "⑥ 금리·대출·거시"
SELF, REG = "월세 자체 흐름", "지역 표시"
ECON = [N1, N2, N4, N5, N6]                 # 해석의 중심: 가격지수·자기 흐름·지역을 뺀 주요 경제 동인
ORDER = ECON + [N3, SELF, REG]


def driver(f):
    if f.startswith("SENT_"):
        return N5                            # 심리 지역차는 ⑤ 시장심리에 포함
    if f in ("past1", "past3", "past6"):
        return SELF
    if f.startswith("R_"):
        return REG
    k = f[:4]
    for code, name in ((D1, N1), (D2, N2), (D3, N3), (D4, N4), (D5, N5)):
        if k in code:
            return name
    return N6


PHASE = [("상승기 21.01~22.06", "2021-01", "2022-06"), ("하락기 22.07~23.06", "2022-07", "2023-06"), ("재상승기 23.07~26.02", "2023-07", "2026-02")]
TT = {"reg": "변화율", "up": "급등", "dn": "급락"}
FINAL = {"reg": ("RF", "ET", "XGB"), "up": ("RF", "ET", "XGB"), "dn": ("XGB",)}
NB = 30
TABLES_ONLY = "--tables" in sys.argv

if not TABLES_ONLY:
    df, X, feats, _ = rm.load("2021-01", os.path.join(EXP, "1_input", "model_input_final.csv"))
    fs = feats["full"]
    G = ORDER
    gid = np.array([G.index(driver(f)) for f in fs])
    n = len(G)
    masks = np.array(list(itertools.product([0, 1], repeat=n)), dtype=bool)      # 256 × 8
    mid = {tuple(m): k for k, m in enumerate(masks)}
    W = {s: math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n) for s in range(n)}
    colmask = masks[:, gid]
    y_all = df["G6"]
    months = [m for m in sorted(df["결정월"].unique()) if pd.Period("2021-01", "M") <= m <= pd.Period("2026-02", "M")]
    rows, chk = [], []
    rng = np.random.default_rng(7)
    t0 = time.time()
    for task in ("dn", "up", "reg"):
        mks = {nm: rm.models_for("reg" if task == "reg" else "clf", False)[nm][1] for nm in FINAL[task]}
        for t in months:
            te = (df["결정월"] == t).values
            trm = ((df["결정월"] >= t - 6 - 47) & (df["결정월"] <= t - 6)).values & y_all.notna().values
            # 12-04 검증 반영: 평가(rolling_models.run)와 같은 행 순서(결정월·지역)로 학습해야 평가한 모형과 같은 모형을 설명함
            # (RF·ET 부트스트랩, XGB subsample 은 행 순서에 따라 결과가 달라짐)
            tr = df.loc[df.index[trm]].sort_values(["결정월", "region"]).index
            yt = y_all.loc[tr].values
            if task == "up":
                yt = (yt >= 1).astype(int)
            if task == "dn":
                yt = (yt <= -1).astype(int)
            if task != "reg" and (yt.sum() < 5 or (len(yt) - yt.sum()) < 5):
                continue
            Xtr, Xte = X.loc[tr, fs].values, X.loc[te, fs].values
            ms = [mk().fit(Xtr, yt) for mk in mks.values()]
            if task == "reg":
                pr = lambda A: np.mean([m.predict(A) for m in ms], axis=0)  # noqa: E731
            else:
                pr = lambda A: np.mean([m.predict_proba(A)[:, 1] for m in ms], axis=0) * 100  # noqa: E731
            bg = Xtr[rng.choice(len(Xtr), NB, replace=False)]
            big = np.repeat(bg[None, None, :, :], len(Xte), 0).repeat(len(masks), 1)    # 시도 × 조합 × 배경 × 변수
            big = np.where(colmask[None, :, None, :], Xte[:, None, None, :], big)
            v = pr(big.reshape(-1, len(fs))).reshape(len(Xte), len(masks), NB).mean(2)
            phi = np.zeros((len(Xte), n))
            for k, msk in enumerate(masks):
                for i in np.where(~msk)[0]:
                    m2 = msk.copy()
                    m2[i] = True
                    phi[:, i] += W[msk.sum()] * (v[:, mid[tuple(m2)]] - v[:, k])
            base, full = v[:, 0], v[:, -1]
            direct = pr(Xte)
            chk.append((TT[task], str(t), float(np.abs(phi.sum(1) + base - full).max()), float(np.abs(full - direct).max())))
            yv = y_all[te].values
            for r, reg in enumerate(df.loc[te, "region"].values):
                for i, g in enumerate(G):
                    rows.append((TT[task], str(t), reg, g, phi[r, i], base[r], full[r], yv[r]))
        print(TT[task], "완료", round(time.time() - t0), "초", flush=True)
    L = pd.DataFrame(rows, columns=["과제", "t", "region", "동인", "phi", "기준값", "예측", "y"])
    L.to_csv(os.path.join(OUT, "driver_shapley_long.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(chk, columns=["과제", "t", "Shapley합 오차(최대)", "배경평균 vs 실제예측 차(최대)"]).to_csv(os.path.join(OUT, "shap_check.csv"), index=False, encoding="utf-8-sig")
else:
    L = pd.read_csv(os.path.join(OUT, "driver_shapley_long.csv"), encoding="utf-8-sig")

# 몫: 전체 8개 기준 / 주요 경제 동인 5개 기준
a = L.groupby(["과제", "동인"])["phi"].apply(lambda s: s.abs().mean()).unstack(0)
share_all = a / a.sum() * 100
share_econ = a.loc[ECON] / a.loc[ECON].sum() * 100
S = pd.concat({"전체 몫%": share_all, "경제 동인 안 몫%": share_econ}, axis=1).reindex(ORDER)
S.round(3).to_csv(os.path.join(OUT, "driver_share.csv"), encoding="utf-8-sig")   # 12-04: 소수 셋째 자리까지 저장 (한 자리 반올림 합이 48.5 → 그림 반올림이 흔들리던 문제)

# 국면별: 부호 있는 평균(+ = 예측을 올림) 과 경제 동인 안 몫
P = []
for nm, s0, s1 in PHASE:
    q = L[(L.t >= s0) & (L.t <= s1)]
    m = q.groupby(["과제", "동인"])["phi"].mean().unstack(0)
    ab = q.groupby(["과제", "동인"])["phi"].apply(lambda s: s.abs().mean()).unstack(0)
    se = ab.loc[ECON] / ab.loc[ECON].sum() * 100
    for task in m.columns:
        for g in ORDER:
            P.append((nm, task, g, m.loc[g, task], se.loc[g, task] if g in ECON else np.nan))
P = pd.DataFrame(P, columns=["국면", "과제", "동인", "평균 기여(%p, +면 올림)", "경제 동인 안 몫%"])
P.round(3).to_csv(os.path.join(OUT, "driver_by_regime.csv"), index=False, encoding="utf-8-sig")

# 급락 확률의 달별 분해 (17개 시도 평균)
dn = L[L.과제 == "급락"]
M = dn.groupby(["t", "동인"])["phi"].mean().unstack().reindex(columns=ORDER)
M["기준값"] = dn.groupby("t")["기준값"].mean()
M["경보확률"] = dn.groupby("t")["예측"].mean()
M["실제급락비율"] = dn.drop_duplicates(["t", "region"]).groupby("t")["y"].apply(lambda v: (v <= -1).mean() * 100)
M.round(3).to_csv(os.path.join(OUT, "crash_monthly_decomp.csv"), encoding="utf-8-sig")

pd.set_option("display.width", 250)
print(S.round(1).to_string())
print(P[P.과제 == "급락"].round(2).to_string())
