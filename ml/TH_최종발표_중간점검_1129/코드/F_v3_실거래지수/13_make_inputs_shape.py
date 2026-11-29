"""13단계: Y '모양' 바꾸기 — 확산 Y, 국면 Y. 행 범위·X는 실행B와 같다(10차 변수 + R-ONE past).

실행F 확산 Y (h=win): "앞으로 win개월 동안 월세가 오른 집(셀)의 비율(%)"
   셀마다 [s−win, s−1] 평균 vs [s, s+win−1] 평균 (로그 ㎡당 환산월세, 셀·월 한 표) → 오른 셀 비율. 두 기간 모두 거래된 셀만(20개 이상).
   '오름' = 로그 차이 > thr%(기본 0)
   모멘텀: past1 = s−1월 거래 셀 중 직전 거래(12개월 안)보다 오른 비율, past3 = s−3~s−1월 합산, past6 = 가장 최근에 확정된 확산값
   급등·급락 = 기준 C (확정된 과거 값의 직전 60개 평균 ± 1SD)
실행G 국면 Y (지수 = T1 실시간판 MA3 등) / 실행G0 (R-ONE, 비교용)
   로그 지수에 BBQ식 전환점: 앞뒤 k개월 안 최고·최저, 고점·저점 번갈아, 한 국면 최소 min_phase개월, 한 주기 최소 min_cycle개월
   급등 칸 = "앞으로 6개월(s~s+5) 안에 저점(상승 전환)", 급락 칸 = "… 고점(하락 전환)"
   전환점은 k개월 뒤에야 확정되므로 정답 확정 = s+5+k → 모형은 h=12로 실행(학습은 결정월 ≤ t−12만, k ≤ 6)
   회귀 칸(G12)은 전환 부호(+1 저점, −1 고점, 0 없음)라 MAE는 보지 않는다.
"""
import os
import shutil

import numpy as np
import pandas as pd

from inputs_lib import FIRST, P, SID, base, build
from rentlib import EXP, RAW, WORK

rt = pd.read_pickle(os.path.join(WORK, "realtime.pkl"))


def save(name, b):
    d = os.path.join(EXP, name, "analysis", "output")
    os.makedirs(d, exist_ok=True)
    b.to_csv(os.path.join(d, "모형입력표_10차_values.csv"), index=False, encoding="utf-8-sig")
    shutil.copy2(os.path.join(EXP, "code", "rolling_models_v3.py"), os.path.join(EXP, name, "analysis", "rolling_models.py"))


def per(reg_series, reg):
    """정수 yyyymm 인덱스 → 이 지역 입력표 행의 값"""
    s = reg_series.copy()
    s.index = pd.PeriodIndex([str(i) for i in s.index], freq="M")
    idx = np.where(base["region"].values == reg)[0]
    return idx, s.reindex(P[idx]).values


def thr_c(y_by_dec, h):
    k = y_by_dec.shift(h)
    mu, sd = k.rolling(60, min_periods=36).mean(), k.rolling(60, min_periods=36).std()
    return mu + sd, mu - sd


def rone_index():
    r = pd.read_csv(os.path.join(RAW, "5_시장과열단기트리거", "V001_월세통합가격지수_A_2024_00054.csv"), encoding="utf-8-sig")
    r = r[r["CLS_NM"].isin(SID) & (r["CLS_FULLNM"].isin(SID) | r["CLS_FULLNM"].str.startswith("전남광주>"))]
    w = r.pivot_table(index="WRTTIME_IDTFR_ID", columns="CLS_NM", values="DTA_VAL")
    w.index = w.index.astype(int)
    return w


# ---------------- 확산 Y ----------------
def diffusion_inputs(name, win=6, thr=0.0, min_cells=20):
    df = pd.read_pickle(os.path.join(WORK, "rent_clean.pkl"))
    df["sido"] = df["sido"].astype(str)
    df["cell"] = df["cell"].astype(str)
    g = f"G{win}"
    b = base.copy()
    for k in (1, 3, 6):
        b[f"RONE_past{k}"] = base[f"past{k}"].values
    for c in ["R_last", "past1", "past3", "past6", "G3", "G6", "r3", "r6"]:
        b[c] = np.nan
    b[f"thr_up_h{win}"], b[f"thr_dn_h{win}"] = np.nan, np.nan
    for reg in SID:
        W = df[df["sido"] == reg].groupby(["ym", "cell"])["y"].mean().unstack()     # 월 × 셀
        full = [int(p.strftime("%Y%m")) for p in pd.period_range(str(W.index.min()), str(W.index.max()), freq="M")]
        W = W.reindex(full)
        avg = W.rolling(win, min_periods=1).mean()                                   # 끝 달 기준 win개월 평균
        diff = pd.Series(np.nan, index=full)
        for i in range(win, len(full) - win):
            a, f = avg.iloc[i - 1], avg.iloc[i + win - 1]                            # 과거창 끝 s−1, 미래창 끝 s+win−1
            ok = a.notna() & f.notna()
            if ok.sum() >= min_cells:
                diff.iloc[i] = ((f[ok] - a[ok]) > thr / 100).mean() * 100
        last = W.ffill(limit=11).shift(1)                                            # 각 셀의 직전 거래값(12개월 안)
        up = ((W - last) > thr / 100).astype(float).where(W.notna() & last.notna())
        n1, u1 = up.notna().sum(axis=1).astype(float).replace(0, np.nan), up.sum(axis=1)
        p1 = (u1 / n1 * 100).shift(1)
        p3 = (u1.rolling(3).sum() / n1.rolling(3).sum() * 100).shift(1)
        p6 = diff.shift(win)                                                         # 가장 최근에 확정된 확산값
        tu, td = thr_c(diff, win)
        for col, ser in ((g, diff), ("past1", p1), ("past3", p3), ("past6", p6), ("R_last", p6), (f"thr_up_h{win}", tu), (f"thr_dn_h{win}", td)):
            idx, v = per(ser, reg)
            b.loc[idx, col] = v
    b[g] = b[g].where(P >= FIRST)
    save(name, b)
    ev = b[(P >= pd.Period("2021-01", "M")) & b[g].notna()]
    print(f"{name}: 평가행 {len(ev)}, 평균 {ev[g].mean():.1f}%, SD {ev[g].std():.1f}, 급등 {(ev[g] >= ev[f'thr_up_h{win}']).mean() * 100:.1f}% "
          f"급락 {(ev[g] <= ev[f'thr_dn_h{win}']).mean() * 100:.1f}%, 기준결측 {int((b[g].notna() & b[f'thr_up_h{win}'].isna()).sum())}")


# ---------------- 국면 Y ----------------
def turning_points(lv, k=6, min_phase=6, min_cycle=15):
    """BBQ 간이판. lv: 로그 수준(정수 yyyymm 인덱스). 반환 {월: +1 저점 / −1 고점}"""
    x = lv.dropna()
    v = x.values
    cand = []
    for i in range(k, len(v) - k):
        w = v[i - k: i + k + 1]
        if v[i] == w.max():
            cand.append([i, -1])
        elif v[i] == w.min():
            cand.append([i, +1])
    changed = True
    while changed:                                     # 같은 종류가 연속이면 더 극단적인 것만, 너무 짧은 국면·주기는 제거
        changed = False
        for j in range(len(cand) - 1):
            (i1, t1), (i2, t2) = cand[j], cand[j + 1]
            if t1 == t2:
                drop = j + 1 if (v[i1] >= v[i2]) == (t1 == -1) else j
                cand.pop(drop)
                changed = True
                break
            if i2 - i1 < min_phase:
                cand.pop(j + 1 if j + 2 < len(cand) else j)
                changed = True
                break
        if not changed:
            for j in range(len(cand) - 2):
                if cand[j + 2][0] - cand[j][0] < min_cycle:
                    cand.pop(j + 1)
                    cand.pop(j + 1)
                    changed = True
                    break
    return {int(x.index[i]): t for i, t in cand}


def regime_inputs(name, series, past_from=None, k=6, min_phase=6, min_cycle=15):
    b = base.copy()
    if past_from is not None:                          # 실거래 계열: 모멘텀은 그 지수, R-ONE past는 X로
        c = build(past_from, [6])
        for kk in (1, 3, 6):
            b[f"RONE_past{kk}"] = base[f"past{kk}"].values
        for col in ["R_last", "past1", "past3", "past6"]:
            b[col] = c[col].values
    b[["G3", "G6", "r3", "r6"]] = np.nan
    b["G12"], b["past12"] = np.nan, 0.0
    tps_all = {}
    for reg in SID:
        s = series[reg].dropna()
        tps = turning_points(np.log(s), k, min_phase, min_cycle)
        tps_all[reg] = tps
        months = list(s.index)
        lab = pd.Series(np.nan, index=months)
        for i in range(len(months)):
            if i + 5 + k >= len(months):               # 전환점 확정에 필요한 뒤 자료가 없음
                break
            fut = [tps[mm] for mm in months[i: i + 6] if mm in tps]
            lab.iloc[i] = fut[0] if fut else 0
        idx, v = per(lab, reg)
        b.loc[idx, "G12"] = v
    b["G12"] = b["G12"].where(P >= FIRST)
    b["thr_up_h12"], b["thr_dn_h12"] = 0.5, -0.5
    save(name, b)
    ev = b[(P >= pd.Period("2021-01", "M")) & b["G12"].notna()]
    ntp = np.median([len(v) for v in tps_all.values()])
    print(f"{name}: 평가행 {len(ev)}, 저점 앞(급등칸) {(ev['G12'] > 0).mean() * 100:.1f}%, 고점 앞(급락칸) {(ev['G12'] < 0).mean() * 100:.1f}%, 지역당 전환점 중위 {ntp:.0f}개")
    pd.DataFrame([(r, m, t) for r, d in tps_all.items() for m, t in d.items()], columns=["지역", "ym", "전환(+1저점/−1고점)"]).to_csv(
        os.path.join(EXP, name, "전환점_목록.csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    diffusion_inputs("실행F_확산Y")
    regime_inputs("실행G_국면Y_T1", rt["T1_실시간_MA3"], rt["T1_실시간_MA3"])
    regime_inputs("실행G0_국면Y_RONE", rone_index())
