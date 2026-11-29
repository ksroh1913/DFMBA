"""16단계: "실거래 월 변화의 대부분은 잡음"의 근거 — 반반 나눠 만든 지수(split-half).
방법: 셀(단지×면적)을 무작위로 반반(A·B) 나눠, 같은 T1 식으로 지수를 두 번 만든다.
  진짜 시장 움직임(신호)은 두 지수에 똑같이 들어가고, 표본 잡음은 서로 따로 들어간다.
  → 두 지수의 월 변화 상관 r = 신호 ÷ (신호 + 반쪽 잡음).  전체 자료 지수의 신호 몫 = 2r/(1+r) (스피어만-브라운)
같은 계산을 6개월 변화에도. 또 시도별 거래 건수와 잡음 크기의 관계(표본이 적을수록 잡음이 크면 '표본 잡음'의 근거).
출력: out/16_반반지수_신뢰도.csv, out/16_반반지수.png
"""
import os
import zlib

import matplotlib
import numpy as np
import pandas as pd

from rentlib import OUT, SIDO, WORK, fix_break, hedonic

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
df = pd.read_pickle(os.path.join(WORK, "rent_clean.pkl"))
df["sido"] = df["sido"].astype(str)
df["cell"] = df["cell"].astype(str)
half = np.array([zlib.crc32(c.encode()) % 2 for c in df["cell"].cat.categories]) if hasattr(df["cell"], "cat") else None
df["half"] = df["cell"].map(lambda c: zlib.crc32(c.encode()) % 2)
mc = pd.read_csv(os.path.join(OUT, "01_시도월별_건수.csv"), index_col=0, encoding="utf-8-sig")

rows, keep = [], {}
for s in SIDO:
    d = df[df["sido"] == s]
    ix = {}
    for h in (0, 1):
        lv, _ = fix_break(hedonic(d[d["half"] == h]))
        ix[h] = lv
    a, b = ix[0].loc[201507:202607], ix[1].loc[201507:202607]
    c = a.index.intersection(b.index)
    m1 = (a.reindex(c).diff() * 100, b.reindex(c).diff() * 100)
    m6 = (a.reindex(c).diff(6) * 100, b.reindex(c).diff(6) * 100)
    r1, r6 = m1[0].corr(m1[1]), m6[0].corr(m6[1])
    sb = lambda r: 2 * r / (1 + r) * 100 if r > 0 else 0.0  # noqa: E731
    rows.append({"시도": s, "월 거래(중위)": float(mc[s].loc[201507:].median()),
                 "반반 상관(월 변화)": r1, "신호 몫%(월 변화, 전체 자료)": sb(r1),
                 "반반 상관(6개월 변화)": r6, "신호 몫%(6개월 변화)": sb(r6)})
    keep[s] = m1
t = pd.DataFrame(rows).set_index("시도").round(2)
t.loc["중앙값"] = t.median()
t.to_csv(os.path.join(OUT, "16_반반지수_신뢰도.csv"), encoding="utf-8-sig")
print(t)
q = t.drop("중앙값")
print("거래 수(로그)와 월 변화 신호 몫의 상관:", round(np.corrcoef(np.log(q["월 거래(중위)"]), q["신호 몫%(월 변화, 전체 자료)"])[0, 1], 2))

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
a, b = keep["서울"]
x = pd.to_datetime(a.index.astype(str), format="%Y%m")
ax[0].plot(x, a.values, lw=1, label="반쪽 A로 만든 지수")
ax[0].plot(x, b.values, lw=1, label="반쪽 B로 만든 지수")
ax[0].set_title(f"서울 월 변화율(%): 같은 시장인데 두 반쪽이 따로 논다 (상관 {t.loc['서울', '반반 상관(월 변화)']:.2f})")
ax[0].legend()
ax[1].scatter(q["월 거래(중위)"], q["신호 몫%(월 변화, 전체 자료)"])
for s, r in q.iterrows():
    ax[1].annotate(s, (r["월 거래(중위)"], r["신호 몫%(월 변화, 전체 자료)"]), fontsize=8)
ax[1].set_xscale("log")
ax[1].set_xlabel("시도 월 거래 건수(중위, 로그)")
ax[1].set_ylabel("월 변화 중 신호 몫(%)")
ax[1].set_title("거래가 적은 시도일수록 잡음이 크다")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "16_반반지수.png"), dpi=110)
