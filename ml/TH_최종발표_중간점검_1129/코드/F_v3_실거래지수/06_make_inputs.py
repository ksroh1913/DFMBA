"""6단계: 모형 입력표 만들기 (10차 입력표 = F_v1 에서 출발).
시점 규칙(10차와 같음): 결정월 s 말에 아는 지수는 s−1월 값까지 (R-ONE 공표 1개월, 실거래 신고 30일 → 같음)
  R_last = R(s−1), past_k = 100·[R(s−1)/R(s−1−k) − 1], G_h = 100·[R(s+h−1)/R(s−1) − 1]
먼저 R-ONE으로 10차 열을 다시 계산해 똑같은지 확인한 뒤, 같은 함수로 T1 실시간판 열을 만든다.
  실행A: Y = R-ONE(그대로) + X에 T1 실시간판 past1·3·6 추가 (T1_past*)
  실행B: Y = T1 실시간판 G3·G6, 모멘텀 = T1 실시간판 past1·3·6, X = 10차 설명변수 + R-ONE past1·3·6(RONE_past*)
         급등·급락 기준 C: 지역별로 결정월 s에 이미 확인된 G_h(결정월 ≤ s−h) 직전 60개 평균 ± 1SD (thr_up_h*, thr_dn_h*)
"""
import os
import shutil

import numpy as np
import pandas as pd

from rentlib import EXP, RAW, ROOT, WORK

F1 = os.path.join(ROOT, "History", "01_F_v1_10차기준재현_11-04")
base = pd.read_csv(os.path.join(F1, "analysis", "output", "모형입력표_10차_values.csv"), encoding="utf-8-sig")
P = pd.PeriodIndex(base["결정월"], freq="M")


def cols_from(series_by_region):
    """지역별 월 지수(정수 yyyymm 인덱스) → 입력표 행 순서에 맞춘 R_last, past1·3·6, G3·G6"""
    out = {k: np.full(len(base), np.nan) for k in ["R_last", "past1", "past3", "past6", "G3", "G6"]}
    for reg, s in series_by_region.items():
        s = s.dropna().copy()
        s.index = pd.PeriodIndex([str(i) for i in s.index], freq="M")
        rows = np.where(base["region"].values == reg)[0]
        for j in rows:
            t = P[j]
            def R(m):
                return s.get(m, np.nan)
            last = R(t - 1)
            out["R_last"][j] = last
            for k in (1, 3, 6):
                out[f"past{k}"][j] = 100 * (last / R(t - 1 - k) - 1)
            for h in (3, 6):
                out[f"G{h}"][j] = 100 * (R(t + h - 1) / last - 1)
    return pd.DataFrame(out)


# --- 1) R-ONE으로 10차 열 재현 확인 ---
r = pd.read_csv(os.path.join(RAW, "5_시장과열단기트리거", "V001_월세통합가격지수_A_2024_00054.csv"), encoding="utf-8-sig")
SID = list(base["region"].unique())
r = r[r["CLS_NM"].isin(SID) & (r["CLS_FULLNM"].isin(SID) | r["CLS_FULLNM"].str.startswith("전남광주>"))]
rone = r.pivot_table(index="WRTTIME_IDTFR_ID", columns="CLS_NM", values="DTA_VAL")
rone.index = rone.index.astype(int)
rc = cols_from({s: rone[s] for s in SID})
for c in ["R_last", "past1", "past3", "past6", "G6"]:
    m = base[c].notna()
    print(f"재현 {c}: 최대 차이 {np.nanmax(np.abs(rc.loc[m, c] - base.loc[m, c])):.2e} (행 {m.sum()})")

# --- 2) T1 실시간판 열 ---
rt = pd.read_pickle(os.path.join(WORK, "realtime.pkl"))["T1_실시간"]
tc = cols_from({s: rt[s] for s in SID})


# 기준 C: 지역별로 결정월 s에 이미 확인된 G_h(결정월 ≤ s−h) 직전 60개(최소 36개) 평균 ± 1SD. 학습·평가 모두 같은 규칙.
# 2011년부터의 실시간판으로 계산 (입력표는 2014.01부터라 길이가 모자람)
def thresholds_long(series_by_region, h):
    up, dn = np.full(len(base), np.nan), np.full(len(base), np.nan)
    for reg, s in series_by_region.items():
        s = s.dropna().copy()
        s.index = pd.PeriodIndex([str(i) for i in s.index], freq="M")
        months = pd.period_range(s.index.min() + 1, P.max(), freq="M")
        last = s.reindex(months - 1).values
        G = pd.Series(100 * (s.reindex(months + h - 1).values / last - 1), index=months)
        k = G.shift(h)
        mu, sd = k.rolling(60, min_periods=36).mean(), k.rolling(60, min_periods=36).std()
        idx = np.where(base["region"].values == reg)[0]
        up[idx] = (mu + sd).reindex(P[idx]).values
        dn[idx] = (mu - sd).reindex(P[idx]).values
    return up, dn


def write(name, df, note):
    d = os.path.join(EXP, name, "analysis", "output")
    os.makedirs(d, exist_ok=True)
    df.to_csv(os.path.join(d, "모형입력표_10차_values.csv"), index=False, encoding="utf-8-sig")
    src = os.path.join(EXP, "code", "rolling_models_v3.py")
    shutil.copy2(src, os.path.join(EXP, name, "analysis", "rolling_models.py"))
    print(name, df.shape, note)


# 실행A
A = base.copy()
for k in (1, 3, 6):
    A[f"T1_past{k}"] = tc[f"past{k}"].values
write("실행A_RONE예측_T1입력", A, "Y=R-ONE, X+T1 past1·3·6")

# 실행B
B = base.copy()
for k in (1, 3, 6):
    B[f"RONE_past{k}"] = base[f"past{k}"].values
for c in ["R_last", "past1", "past3", "past6", "G3", "G6"]:
    B[c] = tc[c].values
B[["r3", "r6"]] = np.nan
# 학습·평가 행은 F_v1과 같게: R-ONE 정답이 있는 결정월만 (2015.07~)
for h in (3, 6):
    B[f"G{h}"] = B[f"G{h}"].where(base[f"G{h}"].notna())
for h in (3, 6):
    B[f"thr_up_h{h}"], B[f"thr_dn_h{h}"] = thresholds_long({s: rt[s] for s in SID}, h)
ev = B[(pd.PeriodIndex(B["결정월"], freq="M") >= pd.Period("2021-01", "M")) & B["G6"].notna()]
print("실행B 평가 기간 기준 C 중앙값: 급등", round(ev["thr_up_h6"].median(), 2), "급락", round(ev["thr_dn_h6"].median(), 2),
      "/ 급등 비율", round((ev["G6"] >= ev["thr_up_h6"]).mean() * 100, 1), "% 급락", round((ev["G6"] <= ev["thr_dn_h6"]).mean() * 100, 1), "%")
print("실행B 기준 결측 행(G6 있는 행 중):", int((B["G6"].notna() & B["thr_up_h6"].isna()).sum()))
write("실행B_T1예측", B, "Y=T1 실시간판, 기준 C")
