"""17단계: 공유용 슬라이드 그림 (한 그림에 한 메시지). 출력: out/slides/*.png
색: R-ONE = 파랑 #2F6DB5, 실거래 = 주황 #D9692B, 배경 #F7F6F2, 글자 #1F2A44
"""
import os
import zlib

import matplotlib
import numpy as np
import pandas as pd

from rentlib import OUT, RAW, SIDO, WORK, fix_break, hedonic

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BG, INK, MUTE, BLUE, ORANGE, GRID = "#FFFFFF", "#1F2A44", "#5A6478", "#2F6DB5", "#D9692B", "#DEDCD3"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 15, "axes.edgecolor": GRID,
                     "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE, "figure.facecolor": BG, "axes.facecolor": BG,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8})
D = os.path.join(OUT, "slides_ppt")
os.makedirs(D, exist_ok=True)
rt = pd.read_pickle(os.path.join(WORK, "realtime.pkl"))
full = pd.read_pickle(os.path.join(WORK, "full.pkl"))
r = pd.read_csv(os.path.join(RAW, "5_시장과열단기트리거", "V001_월세통합가격지수_A_2024_00054.csv"), encoding="utf-8-sig")
r = r[r["CLS_NM"].isin(SIDO) & (r["CLS_FULLNM"].isin(SIDO) | r["CLS_FULLNM"].str.startswith("전남광주>"))]
rone = r.pivot_table(index="WRTTIME_IDTFR_ID", columns="CLS_NM", values="DTA_VAL")
rone.index = rone.index.astype(int)
rone = rone.loc[:202607]


def dt(ix):
    return pd.to_datetime(pd.Index(ix).astype(str), format="%Y%m")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(D, name), dpi=200, facecolor=BG)
    plt.close(fig)


# c1 서울 6개월 변화율
fig, ax = plt.subplots(figsize=(8, 4.4))
for w, c, lab in ((rt["T1_실시간"], ORANGE, "실거래 지수"), (rone, BLUE, "R-ONE")):
    x = (w["서울"] / w["서울"].shift(6) - 1).mul(100).loc[201507:]
    ax.plot(dt(x.index), x.values, color=c, lw=2.4 if c == BLUE else 1.6, label=lab)
ax.axhline(0, color=MUTE, lw=0.8)
ax.set_ylabel("6개월 변화율(%)")
ax.legend(frameon=False, loc="upper left")
save(fig, "c1_서울_6개월변화.png")

# c2 늦은 메아리: 전이 계수
w = pd.read_csv(os.path.join(OUT, "14_R3_전이계수.csv"), index_col=0, encoding="utf-8-sig").iloc[:, 0]
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.bar(w.index, w.values, color=ORANGE, width=0.7)
ax.set_xticks(range(13))
ax.set_xticklabels(["이번\n달"] + [f"{i}" for i in range(1, 13)])
ax.set_xlabel("실거래 변화가 일어난 시점 (몇 개월 전)")
ax.set_ylabel("R-ONE 이번 달 변화에 반영되는 비율")
ax.grid(axis="x", visible=False)
save(fig, "c2_늦은메아리.png")

# c3 이어지는 정도
fig, ax = plt.subplots(figsize=(8, 4.4))
labels = ["지난달 변화 →\n이번 달 변화", "지난 6개월 변화 →\n다음 6개월 변화"]
vals_r, vals_t = [0.90, 0.66], [-0.05, 0.31]
xx = np.arange(2)
ax.bar(xx - 0.18, vals_r, 0.34, color=BLUE, label="R-ONE")
ax.bar(xx + 0.18, vals_t, 0.34, color=ORANGE, label="실거래 지수")
for i in range(2):
    ax.text(i - 0.18, vals_r[i] + 0.03, f"{vals_r[i]:.2f}", ha="center", color=INK, fontsize=16, weight="bold")
    ax.text(i + 0.18, max(vals_t[i], 0) + 0.03, f"{vals_t[i]:.2f}", ha="center", color=INK, fontsize=16, weight="bold")
ax.set_xticks(xx)
ax.set_xticklabels(labels)
ax.set_ylim(-0.15, 1.05)
ax.axhline(0, color=MUTE, lw=0.8)
ax.set_ylabel("상관 (1 = 그대로 이어짐)")
ax.legend(frameon=False, loc="upper right")
ax.grid(axis="x", visible=False)
save(fig, "c3_이어지는정도.png")

# c4 반반 지수 (서울 월 변화)
df = pd.read_pickle(os.path.join(WORK, "rent_clean.pkl"))
df = df[df["sido"].astype(str) == "서울"].copy()
df["cell"] = df["cell"].astype(str)
df["half"] = df["cell"].map(lambda c: zlib.crc32(c.encode()) % 2)
fig, ax = plt.subplots(figsize=(8, 4.4))
for h, c, lab in ((0, ORANGE, "집 절반(A)으로 만든 지수"), (1, "#8C5A9E", "나머지 절반(B)으로 만든 지수")):
    lv, _ = fix_break(hedonic(df[df["half"] == h]))
    m = lv.diff().mul(100).loc[202001:202607]
    ax.plot(dt(m.index), m.values, color=c, lw=1.8, label=lab)
ax.axhline(0, color=MUTE, lw=0.8)
ax.set_ylabel("월 변화율(%)")
ax.legend(frameon=False, loc="upper left", fontsize=13)
save(fig, "c4_반반지수_서울.png")

# c5 선행
x1 = pd.read_csv(os.path.join(OUT, "14_X1_선행상관.csv"), index_col=0, encoding="utf-8-sig").iloc[:, 0]
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.plot(x1.index, x1.values, "o-", color=ORANGE, lw=2.2)
k = int(x1.idxmax())
ax.annotate(f"{k}개월 뒤의 R-ONE과\n가장 닮음 ({x1.max():.2f})", (k, x1.max()), (-6, x1.max() - 0.06), color=INK, fontsize=15, ha="left",
            arrowprops=dict(arrowstyle="-", color=MUTE))
ax.axvline(0, color=MUTE, lw=0.8)
ax.set_xticks(range(-6, 13, 2))
ax.set_xlabel("실거래 6개월 변화를 몇 개월 뒤의 R-ONE 6개월 변화와 비교했나")
ax.set_ylabel("닮은 정도 (상관, 1 = 똑같이 움직임)")
save(fig, "c5_선행.png")

# c2b 실거래 1% 상승 → R-ONE 누적 상승 (전이 계수 누적합)
cum = w.cumsum()
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.axhline(1.0, color=ORANGE, lw=2, ls="--")
ax.text(12, 0.93, "실거래 상승 1%", color=ORANGE, ha="right", fontsize=15)
ax.plot(cum.index, cum.values, "o-", color=BLUE, lw=2.6)
for m in (4, 12):
    ax.annotate(f"{m}개월 뒤 {cum.loc[m]:.2f}%", (m, cum.loc[m]), (m - 0.2 if m == 12 else m + 0.4, cum.loc[m] + 0.12), color=INK, fontsize=15,
                ha="right" if m == 12 else "left", arrowprops=dict(arrowstyle="-", color=MUTE))
ax.set_ylim(0, 1.1)
ax.set_xticks(range(13))
ax.set_xticklabels(["그달"] + [str(i) for i in range(1, 13)])
ax.set_xlabel("실거래가 오른 뒤 몇 개월")
ax.set_ylabel("R-ONE 누적 상승(%)")
save(fig, "c2b_누적반응.png")
print(sorted(os.listdir(D)))
