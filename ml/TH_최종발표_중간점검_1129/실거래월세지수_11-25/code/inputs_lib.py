"""모형 입력표 공통 함수 (07·12가 같이 씀): 지수 → 10차 입력표 형식 + 급등·급락 기준 C.
시점 규칙·기준 C·행 범위는 06(실행B)과 같다.
모멘텀(past1·3·6·12)은 Y와 같은 지수로, X = 10차 설명변수 + R-ONE past1·3·6.
"""
import os
import shutil

import numpy as np
import pandas as pd

from rentlib import EXP, ROOT

F1 = os.path.join(ROOT, "History", "01_F_v1_10차기준재현_11-04")
base = pd.read_csv(os.path.join(F1, "analysis", "output", "모형입력표_10차_values.csv"), encoding="utf-8-sig")
P = pd.PeriodIndex(base["결정월"], freq="M")
SID = list(base["region"].unique())
FIRST = P[base["G6"].notna().values].min()          # R-ONE 첫 정답 결정월(2015-07): 행 범위를 F_v1과 맞춤


def to_period(s):
    s = s.dropna().copy()
    s.index = pd.PeriodIndex([str(i) for i in s.index], freq="M")
    return s


def build(series, hs):
    """series: 지역별 지수. 반환: 입력표 행 순서의 R_last, past1·3·6·12, G_h, thr_up/dn_h (기준 C)"""
    out = {c: np.full(len(base), np.nan) for c in ["R_last", "past1", "past3", "past6", "past12"]
           + [f"G{h}" for h in hs] + [f"thr_{u}_h{h}" for h in hs for u in ("up", "dn")]}
    for reg in SID:
        s = to_period(series[reg])
        months = pd.period_range(s.index.min() + 1, P.max(), freq="M")
        last = pd.Series(s.reindex(months - 1).values, index=months)
        cols = {"R_last": last}
        for k in (1, 3, 6, 12):
            cols[f"past{k}"] = 100 * (last / pd.Series(s.reindex(months - 1 - k).values, index=months) - 1)
        for h in hs:
            G = 100 * (pd.Series(s.reindex(months + h - 1).values, index=months) / last - 1)
            k_ = G.shift(h)                                   # 결정월 s에 확인된 정답(결정월 ≤ s−h)
            mu, sd = k_.rolling(60, min_periods=36).mean(), k_.rolling(60, min_periods=36).std()
            cols[f"G{h}"] = G.where(G.index >= FIRST)
            cols[f"thr_up_h{h}"], cols[f"thr_dn_h{h}"] = mu + sd, mu - sd
        idx = np.where(base["region"].values == reg)[0]
        for c, v in cols.items():
            out[c][idx] = v.reindex(P[idx]).values
    return pd.DataFrame(out)


def write(name, series, hs):
    b = base.copy()
    for k in (1, 3, 6):
        b[f"RONE_past{k}"] = base[f"past{k}"].values
    c = build(series, hs)
    for col in ["R_last", "past1", "past3", "past6"]:
        b[col] = c[col].values
    b[["G3", "G6", "r3", "r6"]] = np.nan
    for h in hs:
        b[f"G{h}"] = c[f"G{h}"].values
        if h == 12:
            b["past12"] = c["past12"].values            # Mom(past_h) 참고 예측용. 설명변수에서는 rolling_models_v3가 제외
        b[f"thr_up_h{h}"], b[f"thr_dn_h{h}"] = c[f"thr_up_h{h}"].values, c[f"thr_dn_h{h}"].values
    d = os.path.join(EXP, name, "analysis", "output")
    os.makedirs(d, exist_ok=True)
    b.to_csv(os.path.join(d, "모형입력표_10차_values.csv"), index=False, encoding="utf-8-sig")
    shutil.copy2(os.path.join(EXP, "code", "rolling_models_v3.py"), os.path.join(EXP, name, "analysis", "rolling_models.py"))
    for h in hs:
        ev = b[(P >= pd.Period("2021-01", "M")) & b[f"G{h}"].notna()]
        miss = int((b[f"G{h}"].notna() & b[f"thr_up_h{h}"].isna()).sum())
        print(f"{name} h={h}: 평가행 {len(ev)}, 급등 {(ev[f'G{h}'] >= ev[f'thr_up_h{h}']).mean() * 100:.1f}% "
              f"급락 {(ev[f'G{h}'] <= ev[f'thr_dn_h{h}']).mean() * 100:.1f}%, 변화 표준편차 {ev[f'G{h}'].std():.2f}, 기준 결측 {miss}")
