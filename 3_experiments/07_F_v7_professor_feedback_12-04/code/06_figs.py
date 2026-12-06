"""F_v7 6단계: 보고서 그림 (PNG → out/). 06_report.py 가 HTML에 넣는다.
  fig1 서울·부산 예: 원지수 vs 계절조정 vs 3개월 평균 (+ 달별 계절요인)
  fig2 전국 평균 흐름: 실제 6개월 변화 vs 예측(E3), 급락 확률 — 국면 음영 (R-ONE S15)
  fig3 시도별 AR 대비 개선율 (R-ONE S15)
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
RES = os.path.join(EXP, "out")
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})
NAVY, ORANGE, TEAL, GRAY, RED, GREEN = "#1F2A44", "#D9692B", "#2A9D8F", "#9AA5B8", "#C0392B", "#2E8B57"

S = pd.read_csv(os.path.join(RES, "01_스무딩지수_로그.csv"), encoding="utf-8-sig", header=[0, 1], index_col=0)
S.index = pd.PeriodIndex(S.index, freq="M").to_timestamp()
fig, ax = plt.subplots(1, 3, figsize=(17, 4.4), gridspec_kw={"width_ratios": [1.3, 1.3, 1]})
for a, g in zip(ax[:2], ("서울", "부산")):
    x = S.loc["2018-01":]
    for k, lab, c, lw in (("Y10", "원지수(실거래)", GRAY, 1.2), ("Y11", "STL 계절조정", ORANGE, 1.6), ("Y13", "계절조정 + 3개월 평균", NAVY, 2.0)):
        a.plot(x.index, 100 * np.exp(x[(k, g)] - x[(k, g)].iloc[0]), color=c, lw=lw, label=lab)
    a.set_title(f"{g}: 실거래 월세지수 (2018.01 = 100)", loc="left", fontsize=11)
    a.legend(frameon=False, fontsize=9)
raw = S["Y10"].diff() * 100
raw = raw[(raw.index >= "2014-01-01") & (raw.index <= "2025-12-01")]
f = raw.groupby(raw.index.month).mean().mean(axis=1)
ax[2].bar(f.index, f.values, color=[ORANGE if v > 0 else NAVY for v in f.values])
ax[2].set_xticks(range(1, 13))
ax[2].set_xlabel("월")
ax[2].set_title("실거래 지수 달별 평균 변화(%, 17개 시도, 2014~2025)\n여름~가을 이사철에 오르고 봄에 내림 = 계절성", loc="left", fontsize=11)
fig.savefig(os.path.join(RES, "fig1_계절조정.png"), dpi=130, bbox_inches="tight")
plt.close(fig)

N = pd.read_csv(os.path.join(RES, "05_전국흐름.csv"), encoding="utf-8-sig")
n = N[N.모형 == "R-ONE · S15 최종 + 심리 32개"].copy()
n["t"] = pd.PeriodIndex(n.t, freq="M").to_timestamp()
fig, ax = plt.subplots(2, 1, figsize=(15, 6.4), sharex=True)
for a in ax:
    for (s, e), c in ((("2021-01", "2022-06"), "#FBE9DC"), (("2022-07", "2023-06"), "#DCE6F4"), (("2023-07", "2026-02"), "#E5F1E8")):
        a.axvspan(pd.Timestamp(s), pd.Timestamp(e) + pd.offsets.MonthEnd(0), color=c, zorder=0)
ax[0].plot(n.t, n.y, color=NAVY, lw=2, label="실제 앞으로 6개월 변화 (17개 시도 평균)")
ax[0].plot(n.t, n.E3, color=ORANGE, lw=1.6, label="예측 E3")
ax[0].plot(n.t, n.AR, color=GRAY, lw=1.2, ls="--", label="AR(자기 과거만)")
ax[0].axhline(0, color="black", lw=0.6)
ax[0].legend(frameon=False, fontsize=9, ncol=3, loc="upper right")
ax[0].set_title("R-ONE 월세 · S15: 상승기(주황) / 하락기(파랑) / 재상승기(초록)", loc="left", fontsize=11)
ax[1].plot(n.t, n.Pdn, color=RED, lw=1.8, label="급락 확률 평균 (XGB)")
ax[1].plot(n.t, n.dn, color=NAVY, lw=1.2, ls=":", label="실제 급락 비율 (17개 시도 중)")
ax[1].legend(frameon=False, fontsize=9, loc="upper right")
ax[1].set_ylabel("비율")
fig.savefig(os.path.join(RES, "fig2_국면흐름.png"), dpi=130, bbox_inches="tight")
plt.close(fig)

R = pd.read_csv(os.path.join(RES, "05_시도별.csv"), encoding="utf-8-sig")
r = R[R.모형 == "R-ONE · S15 최종 + 심리 32개"].sort_values("AR 대비 개선율 E3")
fig, ax = plt.subplots(figsize=(9, 5.2))
ax.barh(r.시도, 100 * r["AR 대비 개선율 E3"], color=[RED if v < 0 else (GRAY if v < 0.05 else GREEN) for v in r["AR 대비 개선율 E3"]])
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("AR(자기 과거만) 대비 변화율 오차 개선 (%)")
ax.set_title("시도별: 어디서 잘 되고 어디서 안 됐나 (R-ONE · S15, E3)", loc="left", fontsize=11)
fig.savefig(os.path.join(RES, "fig3_시도별.png"), dpi=130, bbox_inches="tight")
plt.close(fig)
print("그림 3개 저장")

# fig4 스무딩의 맞바꿈: 부드럽게 할수록 맞히기 쉬워지지만(급락 ROC↑) R-ONE보다 앞서던 달 수가 줄어든다
LD = pd.read_csv(os.path.join(RES, "11_선행성.csv"), encoding="utf-8-sig")
KK = pd.read_csv(os.path.join(RES, "04_핵심지표.csv"), encoding="utf-8-sig")
KK = KK.rename(columns={KK.columns[0]: "실험"})
LD["코드"] = LD.지수.str.split(" ").str[0]
KK["코드"] = KK.실험.str.split(" ").str[0]
J = LD.merge(KK, on="코드")
fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))
for a, col, lab in ((ax[0], "급락 XGB ROC-AUC", "급락 ROC-AUC (높을수록 잘 맞힘)"), (ax[1], "변화율 E3 적응가중 AR 대비 개선율", "변화율: AR(자기 과거만) 대비 개선율")):
    a.scatter(J["가장 잘 맞는 선행(개월)"], J[col], s=60, color=ORANGE, zorder=3)
    for _, r in J.iterrows():
        a.annotate(r.지수.replace("STL 계절조정", "계절조정"), (r["가장 잘 맞는 선행(개월)"], r[col]), fontsize=8, xytext=(4, 2), textcoords="offset points")
    rv = KK[KK.코드 == "R00"][col].iloc[0]
    a.axhline(rv, color=NAVY, ls="--", lw=1)
    a.text(a.get_xlim()[0] if False else -2.4, rv, " R-ONE", color=NAVY, va="bottom", fontsize=9)
    a.set_xlabel("실거래 지수가 R-ONE보다 몇 달 앞서나 (+ = 앞섬, - = 늦음)")
    a.set_title(lab, loc="left", fontsize=11)
fig.suptitle("부드럽게 할수록 맞히기는 쉬워지지만, R-ONE보다 먼저 알려 주던 장점(3개월 선행)이 사라진다 (- = R-ONE보다 늦음)", x=0.01, ha="left", y=1.02, fontsize=12.5)
fig.savefig(os.path.join(RES, "fig4_스무딩맞바꿈.png"), dpi=130, bbox_inches="tight")
plt.close(fig)
print("fig4 저장")
