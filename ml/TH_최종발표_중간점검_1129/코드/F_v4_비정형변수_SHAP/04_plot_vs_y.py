"""F_v4 4단계: 새 변수 4묶음 vs Y(R-ONE 앞으로 6개월 변화율) 그림. 서울 + 17개 시도 상관.
같은 결정월에 놓음: 변수 = 그때 알던 값(s−1월까지), Y = 그때부터 6개월 뒤까지의 R-ONE 변화.
출력: out/04_변수_vs_Y_서울.png, out/04_변수_vs_Y_상관.csv
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
d = pd.read_csv(os.path.join(EXP, "실행E_전체", "analysis", "output", "모형입력표_10차_values.csv"), encoding="utf-8-sig")
d["P"] = pd.PeriodIndex(d["결정월"], freq="M")
d = d[(d["P"] >= pd.Period("2015-07", "M"))]
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11})
VARS = [("REG_규제비중", "① 규제·대출: 규제지역에 있는 월세 거래 비중(%)", "#6B4C9A"),
        ("T1_lag2_3", "② 실거래 시차: 실거래 지수의 2~5개월 전 3개월 변화(%)", "#D9692B"),
        ("SENT_소비심리_지역차", "③ 심리 지역차: 소비심리지수 - 17개 시도 평균", "#2A9D8F"),
        ("JS_역전세비율", "④ 역전세: 2년 전보다 싸게 계약된 전세 비율(%)", "#8C6D31")]
rows = []
fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
s = d[d["region"] == "서울"]
x = s["P"].dt.to_timestamp()
for ax, (v, title, c) in zip(axes.flat, VARS):
    ax.plot(x, s[v], color=c, lw=2, label=title.split(": ")[0][2:])
    ax.set_title(title, fontsize=12, loc="left")
    ax.tick_params(axis="y", colors=c)
    ax2 = ax.twinx()
    ax2.plot(x, s["G6"], color="#2F6DB5", lw=1.6, ls="--", label="Y: R-ONE 앞으로 6개월 변화율(%)")
    ax2.axhline(0, color="#2F6DB5", lw=0.5, alpha=0.5)
    ax2.tick_params(axis="y", colors="#2F6DB5")
    ok = d[[v, "G6"]].dropna()
    pooled = ok[v].corr(ok["G6"])
    within = d.groupby("region").apply(lambda g: g[v].corr(g["G6"])).median()
    seoul = s[v].corr(s["G6"])
    rows.append({"변수": title, "서울 상관": round(seoul, 2), "17개 시도 합쳐서": round(pooled, 2), "시도별 상관 중앙값": round(within, 2)})
    ax.text(0.01, 0.03, f"Y와 상관: 서울 {seoul:+.2f} · 시도별 중앙값 {within:+.2f}", transform=ax.transAxes, fontsize=10, color="#1F2A44",
            bbox=dict(facecolor="white", edgecolor="#D5DAE3", boxstyle="round,pad=0.3"))
    if v == "REG_규제비중":
        ax2.legend(loc="center right", fontsize=9, frameon=False)
fig.suptitle("서울: 새 변수(실선, 왼쪽 축) vs Y = R-ONE 앞으로 6개월 변화율(파란 점선, 오른쪽 축)", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(EXP, "out", "04_변수_vs_Y_서울.png"), dpi=130)
t = pd.DataFrame(rows)
t.to_csv(os.path.join(EXP, "out", "04_변수_vs_Y_상관.csv"), index=False, encoding="utf-8-sig")
print(t.to_string(index=False))
