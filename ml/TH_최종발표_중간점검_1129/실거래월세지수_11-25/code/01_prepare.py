"""1단계: V006 아파트 전월세 실거래(17개 시도) → 정제한 월세 계약 표 (work/rent_clean.pkl).
정제 규칙(계획 v2 2-1):
  대상   월세 계약(월세 > 0), 전용 10~200㎡, 2011.01~2026.07
  제외 ① 2021.06 이후 '갱신' 계약 (5% 상한으로 시세보다 낮음)
  제외 ② 준전세: 보증금 > 월세 240개월치
  환산   환산월세 = 월세 + 보증금 × 전월세전환율(V004 시도·월) ÷ 12 → ㎡당, 로그
  제외 ③ 시도·연도별 상하위 1%
  셀     단지(aptSeq) × 전용면적(0.5㎡ 반올림)
"""
import os

import numpy as np
import pandas as pd

from rentlib import END, OUT, RAW, START, WORK

SRC = os.path.join(RAW, "4_임대시장수급전환구조", "V006_아파트전월세실거래_시도별")
COLS = ["aptSeq", "buildYear", "contractType", "deposit", "excluUseAr", "floor", "monthlyRent", "sggCd", "_dealYmd"]


def num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")


parts, log = [], []
for f in sorted(os.listdir(SRC)):
    sido = f.replace("V006_", "").replace(".csv.gz", "")
    d = pd.read_csv(os.path.join(SRC, f), usecols=COLS, dtype=str, encoding="utf-8-sig")
    t = pd.DataFrame({
        "sido": sido, "sgg": d["sggCd"].astype(str), "apt": d["aptSeq"].astype(str),
        "ym": pd.to_numeric(d["_dealYmd"], errors="coerce"),
        "built": pd.to_numeric(d["buildYear"], errors="coerce"),
        "area": pd.to_numeric(d["excluUseAr"], errors="coerce"),
        "floor": pd.to_numeric(d["floor"], errors="coerce"),
        "deposit": num(d["deposit"]), "rent": num(d["monthlyRent"]), "ctype": d["contractType"].fillna("").astype(str),
    })
    n0 = len(t)
    t = t[(t["rent"] > 0) & (t["deposit"] >= 0) & t["area"].between(10, 200) & t["ym"].between(START, END)]
    n1 = len(t)
    renew = t["ctype"].eq("갱신") & (t["ym"] >= 202106)
    semi = t["deposit"] > t["rent"] * 240
    t = t[~renew & ~semi]
    log.append({"시도": sido, "전체신고": n0, "월세계약": n1, "갱신제외": int(renew.sum()), "준전세제외": int((semi & ~renew).sum())})
    parts.append(t)
    print(sido, f"{n0:,} → {len(t):,}", flush=True)

df = pd.concat(parts, ignore_index=True)
df["ym"] = df["ym"].astype(int)
df["year"] = df["ym"] // 100

cv = pd.read_csv(os.path.join(RAW, "3_금융여건상대가격", "V004_전월세전환율_A_2024_00156.csv"), encoding="utf-8-sig")
cv = cv.dropna(subset=["WRTTIME_IDTFR_ID"])
cv["ym"] = cv["WRTTIME_IDTFR_ID"].astype(int)
cvw = cv.pivot_table(index="ym", columns="CLS_NM", values="DTA_VAL").sort_index().ffill().bfill()
# 세종은 전환율이 따로 없어 전국 값 사용
cmap = {s: (s if s in cvw.columns else "전국") for s in df["sido"].unique()}
conv = cvw.stack().rename("conv")
key = pd.MultiIndex.from_arrays([df["ym"], df["sido"].map(cmap)])
df["conv"] = conv.reindex(key).to_numpy()
df["req"] = df["rent"] + df["deposit"] * df["conv"] / 100 / 12
df["y"] = np.log(df["req"] / df["area"])

q = df.groupby(["sido", "year"])["y"].quantile([0.01, 0.99]).unstack()
q.columns = ["lo", "hi"]
df = df.join(q, on=["sido", "year"])
out1 = ~df["y"].between(df["lo"], df["hi"])
df = df[~out1].drop(columns=["lo", "hi"])

df["cell"] = df["apt"] + "_" + (df["area"] * 2).round().astype(int).astype(str)
age = df["year"] - df["built"]
df["new0"] = (age <= 0).astype("float32")
df["new1"] = (age == 1).astype("float32")
fl = df["floor"]
df["fl1"] = (fl <= 1).astype("float32")
df["fl2"] = fl.between(2, 4).astype("float32")
df["fl20"] = (fl >= 20).astype("float32")
df["gangnam"] = df["sgg"].isin({"11500", "11470", "11530", "11545", "11560", "11590", "11620", "11650", "11680", "11710", "11740"})
df["age"] = age.clip(lower=0).astype("float32")          # 층화·이중대체 지수용
keep = ["sido", "sgg", "apt", "cell", "ym", "year", "req", "y", "area", "age", "fl1", "fl2", "fl20", "new0", "new1", "gangnam"]
df = df[keep]
for c in ["sido", "sgg", "apt", "cell"]:
    df[c] = df[c].astype("category")
df.to_pickle(os.path.join(WORK, "rent_clean.pkl"))

lg = pd.DataFrame(log).set_index("시도")
lg["상하위1%제외"] = df.groupby("sido", observed=True).size().reindex(lg.index)
lg["상하위1%제외"] = lg["월세계약"] - lg["갱신제외"] - lg["준전세제외"] - lg["상하위1%제외"]
lg["최종"] = df.groupby("sido", observed=True).size().reindex(lg.index)
lg.loc["합계"] = lg.sum()
lg.to_csv(os.path.join(OUT, "01_정제_건수.csv"), encoding="utf-8-sig")
print(lg)

mc = df.groupby(["ym", "sido"], observed=True).size().unstack()
mc.to_csv(os.path.join(OUT, "01_시도월별_건수.csv"), encoding="utf-8-sig")
print("셀 수:", df["cell"].nunique(), " 단지 수:", df["apt"].nunique())
