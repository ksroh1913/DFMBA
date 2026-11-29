"""11단계: 지수화 방법별 품질 비교 (모두 실시간판, 2015.06~, 17개 시도 중앙값).
변동성(6개월 변화 SD) / R-ONE과 상관(6·12개월) / 선행(개월) / 잡음(월 변화 1차 자기상관, 음수면 들쭉날쭉) / 월 변화 SD
출력: out/11_지수방법_비교.csv
"""
import os

import pandas as pd

from rentlib import OUT, RAW, SIDO, WORK

alt = pd.read_pickle(os.path.join(WORK, "alt_realtime.pkl"))
rt = pd.read_pickle(os.path.join(WORK, "realtime.pkl"))
series = {"T1 셀고정효과(현재)": rt["T1_실시간"], "T1 MA3": rt["T1_실시간_MA3"]}
for k in ("R_반복임대", "S_층화중위", "D_이중대체"):
    series[k] = alt[k]
    series[k + " MA3"] = alt[k + "_MA3"]
r = pd.read_csv(os.path.join(RAW, "5_시장과열단기트리거", "V001_월세통합가격지수_A_2024_00054.csv"), encoding="utf-8-sig")
r = r[r["CLS_NM"].isin(SIDO) & (r["CLS_FULLNM"].isin(SIDO) | r["CLS_FULLNM"].str.startswith("전남광주>"))]
rone = r.pivot_table(index="WRTTIME_IDTFR_ID", columns="CLS_NM", values="DTA_VAL")
rone.index = rone.index.astype(int)


def ch(s, k):
    return (s / s.shift(k) - 1) * 100


rows = []
for name, w in series.items():
    per = []
    for s in SIDO:
        a = w[s].dropna()
        c = a.index.intersection(rone[s].dropna().index)
        c = c[c >= 201506]
        a6, b6 = ch(a, 6).reindex(c), ch(rone[s], 6).reindex(c)
        lags = {k: a6.corr(b6.shift(-k)) for k in range(-6, 7)}
        m1 = ch(a, 1).reindex(c)
        per.append({"변동성6": a6.std(), "월변화SD": m1.std(), "상관6": a6.corr(b6),
                    "상관12": ch(a, 12).reindex(c).corr(ch(rone[s], 12).reindex(c)),
                    "선행": max(lags, key=lambda k: lags[k] if pd.notna(lags[k]) else -9), "잡음AC1": m1.autocorr(1)})
    p = pd.DataFrame(per, index=SIDO)
    rows.append({"방법": name, **p.median().round(2).to_dict(), "서울_상관6": round(p.loc["서울", "상관6"], 2),
                 "세종_월변화SD": round(p.loc["세종", "월변화SD"], 2)})
t = pd.DataFrame(rows).set_index("방법")
t.to_csv(os.path.join(OUT, "11_지수방법_비교.csv"), encoding="utf-8-sig")
pd.set_option("display.width", 220)
print(t)
