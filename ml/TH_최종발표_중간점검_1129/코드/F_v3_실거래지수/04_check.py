"""4단계: 점검. R-ONE과 비교, 실시간판 vs 전체추정판, 급등·급락 기준, 강남−강북 격차, 작은 지역, 그림.
비교 기간: R-ONE이 있는 2015.06~2026.07. 지표는 지역별로 계산해 17개 시도 중앙값.
  변동성 = 6개월 변화율 표준편차 / 상관6·상관12 = R-ONE 6·12개월 변화율과 상관
  선행 = R-ONE 6개월 변화율과 상관이 가장 큰 시차(+면 우리가 먼저) / 잡음 = 월 변화율 1차 자기상관(음수면 들쭉날쭉)
"""
import os

import matplotlib
import numpy as np
import pandas as pd

from rentlib import OUT, RAW, SIDO, WORK

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

full = pd.read_pickle(os.path.join(WORK, "full.pkl"))
rt = pd.read_pickle(os.path.join(WORK, "realtime.pkl"))
allix = {**full, **rt}

r = pd.read_csv(os.path.join(RAW, "5_시장과열단기트리거", "V001_월세통합가격지수_A_2024_00054.csv"), encoding="utf-8-sig")
ok = r["CLS_FULLNM"].isin(SIDO + ["전국", "서울>강남지역", "서울>강북지역"]) | r["CLS_FULLNM"].eq("전남광주>광주")
rone = r[ok].pivot_table(index="WRTTIME_IDTFR_ID", columns="CLS_NM", values="DTA_VAL")
rone.index = rone.index.astype(int)
rone = rone.loc[:202607]
rone = rone / rone.loc[202001] * 100
allix["R-ONE"] = rone


def ch(s, k):
    return (s / s.shift(k) - 1) * 100


# ---- 1. R-ONE과 비교 ----
rows = []
for name, w in allix.items():
    per = []
    for s in w.columns:
        if s not in rone:
            continue
        a = w[s].dropna()
        common = a.index.intersection(rone[s].dropna().index)
        common = common[common >= 201506]
        a6, b6 = ch(a, 6).reindex(common), ch(rone[s], 6).reindex(common)
        a12, b12 = ch(a, 12).reindex(common), ch(rone[s], 12).reindex(common)
        lags = {k: a6.corr(b6.shift(-k)) for k in range(-6, 7)}
        per.append({"지역": s, "변동성": a6.std(), "상관6": a6.corr(b6), "상관12": a12.corr(b12),
                    "선행": max(lags, key=lambda k: lags[k] if pd.notna(lags[k]) else -9),
                    "잡음": a.pct_change().reindex(common).autocorr(1), "시작": int(a.index.min())})
    p = pd.DataFrame(per).set_index("지역")
    sido = p.loc[[s for s in SIDO if s in p.index]]
    row = {"계열": name, **sido.median(numeric_only=True).round(2).to_dict()}
    for extra in ["전국", "서울", "강남지역"]:
        if extra in p.index:
            row[f"{extra}_상관6"] = round(p.loc[extra, "상관6"], 2)
    rows.append(row)
cmp_ = pd.DataFrame(rows).set_index("계열")
cmp_.to_csv(os.path.join(OUT, "04_R-ONE비교.csv"), encoding="utf-8-sig")
pd.set_option("display.width", 220)
print(cmp_, "\n")

# ---- 2. 실시간판 vs 전체추정판 (T1) ----
f, v = full["T1"], rt["T1_실시간"]
rr = []
for s in f.columns:
    a, b = f[s].dropna(), v[s].dropna()
    c = a.index.intersection(b.index)
    c = c[c >= 201301]
    rr.append({"지역": s, "월변화_상관": a.pct_change().reindex(c).corr(b.pct_change().reindex(c)),
               "6개월변화_상관": ch(a, 6).reindex(c).corr(ch(b, 6).reindex(c)),
               "6개월변화_평균차(%p)": (ch(a, 6) - ch(b, 6)).reindex(c).abs().mean()})
rr = pd.DataFrame(rr).set_index("지역").round(3)
rr.to_csv(os.path.join(OUT, "04_실시간판_vs_전체추정판.csv"), encoding="utf-8-sig")
print(rr.median().round(3), "\n")

# ---- 3. 급등·급락 기준 후보 비교 (평가 결정월 2021.01~, 중간발표와 같은 기간) ----
# A 지역별 2019 이전 평균±1SD / B 17개 시도 합동 2019 이전 평균±1SD(TEST 방식)
# C 지역별 직전 60개월 이동 평균±1SD(그때까지 자료만) / D 변동성 비례 고정: ±1 × (이 지수 SD ÷ R-ONE SD, 2015.06~2018 합동)
def fwd_long(w, k):
    w = w[[s for s in SIDO if s in w]]
    return ((w.shift(-k) / w - 1) * 100)


r6 = {k: fwd_long(rone, k) for k in (6, 12)}


def rate(ev, cond):
    return cond.where(ev.notna()).stack().astype(float).mean() * 100

th = []
for name in ["R-ONE", "T1", "T1_MA3", "T1_KF", "T1_실시간", "T1_실시간_MA3", "T2_K100", "T2_K100_MA3", "T3_K60v_MA3"]:
    for k in (6, 12):
        f = fwd_long(allix[name], k)
        ev = f.loc[202101:]
        pre = f.loc[:201812]
        if name == "R-ONE":
            pre = pre.loc[201506:]
        out = {}
        # A
        up, dn = pre.mean() + pre.std(), pre.mean() - pre.std()
        out["A_급등%"], out["A_급락%"] = rate(ev, ev > up), rate(ev, ev < dn)
        # B
        pl = pre.stack()
        out["B_기준"] = f"+{pl.mean() + pl.std():.1f}/{pl.mean() - pl.std():.1f}"
        out["B_급등%"], out["B_급락%"] = rate(ev, ev > pl.mean() + pl.std()), rate(ev, ev < pl.mean() - pl.std())
        # C: 결정월 t의 기준 = t−k 이전 60개월 정답들(이미 확인된 것)의 평균±SD
        known = f.shift(k)
        mu, sd = known.rolling(60, min_periods=36).mean(), known.rolling(60, min_periods=36).std()
        out["C_급등%"] = rate(ev, ev > (mu + sd).loc[202101:])
        out["C_급락%"] = rate(ev, ev < (mu - sd).loc[202101:])
        # D
        scale = f.loc[201506:201812].stack().std() / r6[k].loc[201506:201812].stack().std()
        out["D_기준"] = f"±{scale:.1f}"
        out["D_급등%"], out["D_급락%"] = rate(ev, ev > scale), rate(ev, ev < -scale)
        th.append({"계열": name, "기간": f"{k}개월", **{a: (round(b, 1) if isinstance(b, float) else b) for a, b in out.items()}})
th = pd.DataFrame(th).set_index(["계열", "기간"])
th.to_csv(os.path.join(OUT, "04_급등급락_기준.csv"), encoding="utf-8-sig")
print(th, "\n")

# ---- 4. 강남−강북 격차 (T4) ----
gap = {}
for name, w in [("T1", full["T1"]), ("T1_실시간", rt["T1_실시간"]), ("R-ONE", rone)]:
    for k in (6, 12):
        gap[f"{name}_{k}개월"] = ch(w["강남지역"], k) - ch(w["강북지역"], k)
gap = pd.DataFrame(gap).loc[201101:]
gap.index.name = "ym"
gap.round(3).to_csv(os.path.join(OUT, "04_강남강북_격차.csv"), encoding="utf-8-sig")
g = gap.loc[201506:]
gs = pd.DataFrame({"표준편차": g.std(), "R-ONE격차와_상관": [g[c].corr(g[f"R-ONE_{c.split('_')[-1]}"]) for c in g.columns]}).round(2)
gs.to_csv(os.path.join(OUT, "04_강남강북_격차_요약.csv"), encoding="utf-8-sig")
print(gs, "\n")

# ---- 5. 작은 지역(월 30건 미만인 달) ----
mc = pd.read_csv(os.path.join(OUT, "01_시도월별_건수.csv"), index_col=0, encoding="utf-8-sig")
small = pd.DataFrame({"월30건미만_달수": (mc < 30).sum(), "그중_2015이전": (mc.loc[:201412] < 30).sum(), "최소": mc.min(), "중위": mc.median()})
small.to_csv(os.path.join(OUT, "04_작은지역.csv"), encoding="utf-8-sig")
print(small[small["월30건미만_달수"] > 0], "\n")

# ---- 그림 ----
def dt(ix):
    return pd.to_datetime(pd.Index(ix).astype(str), format="%Y%m")


fig, axes = plt.subplots(4, 1, figsize=(11, 13))
for ax, s in zip(axes, ["전국", "서울", "부산", "제주"]):
    for name, st in [("R-ONE", "k-"), ("T1", "b-"), ("T1_실시간", "c--"), ("T2_K100_MA3", "r-")]:
        w = allix[name]
        if s in w:
            x = ch(w[s], 6).dropna()
            ax.plot(dt(x.index), x.values, st, lw=1.1, label=name)
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(pd.Timestamp("2021-06-01"), color="orange", lw=0.6, ls=":")
    ax.set_title(f"{s} · 6개월 변화율(%)")
    ax.legend(fontsize=8, ncol=4)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "04_6개월변화율_비교.png"), dpi=110)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for s, st in [("전국", "-"), ("서울", "--")]:
    axes[0].plot(dt(full["T1"].index), full["T1"][s], "b" + st, lw=1.2, label=f"T1 {s}")
    axes[0].plot(dt(rone.index), rone[s], "k" + st, lw=1.2, label=f"R-ONE {s}")
axes[0].set_title("지수 수준 (2020.01 = 100)")
axes[0].legend(fontsize=8)
for c, st in [("T1_12개월", "b-"), ("R-ONE_12개월", "k-")]:
    x = gap[c].dropna()
    axes[1].plot(dt(x.index), x.values, st, lw=1.2, label=c)
axes[1].axhline(0, color="gray", lw=0.5)
axes[1].set_title("서울 강남-강북 12개월 변화율 격차(%p)")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "04_수준_강남강북.png"), dpi=110)
print("그림 저장")
