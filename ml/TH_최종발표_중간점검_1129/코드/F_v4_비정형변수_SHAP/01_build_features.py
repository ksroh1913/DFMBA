"""F_v4 1단계: 새 설명변수(X) 만들기 — 시도 × 결정월. 결정월 s에는 s−1월까지의 정보만 쓴다.
기준 입력표 = F_v3 실행A (Y = R-ONE 6개월 변화, X = 10차 변수 + 실거래 T1 실시간판 past1·3·6).

G1 규제·대출 (규제지역 이력 02_데이터\\0_자료조사\\규제지역_이력_11-29)
   REG_규제비중      시도 월세 거래 중 규제지역(조정대상 또는 투기과열)에 있는 비중(%) — 가중 = 직전 해 시군구별 월세 거래 수
   REG_투기과열비중  같은 방식, 투기과열지구만
   REG_국면          0 = 없음, 1 = 일부(50% 미만), 2 = 절반 이상
   REG_규제비중_Δ6   6개월 변화(%p)
   REG_실효LTV       무주택 일반 기준 LTV(%)를 시군구 상태별로 붙여 위 가중으로 평균
G2 실거래 시차 (F_v3 T1 실시간판)
   T1_lag2_3   2개월 전까지의 3개월 변화 = T1(s−2) ÷ T1(s−5)   (영향이 1~5개월에 몰리는 점 반영)
   T1_past12   12개월 변화 = T1(s−1) ÷ T1(s−13)
G3 심리·수급의 지역차 (부동산원, 2_정리자료)
   SENT_소비심리_지역차   시도 소비심리지수 − 17개 시도 평균 (파일에 전국 행 없음)
   SENT_매매수급_지역차   시도 매매수급동향 − 17개 시도 평균
G4 역전세 (V006 전세 계약)
   JS_역전세비율   그 달 전세 거래가 있는 셀 중, 같은 셀의 약 2년 전(21~27개월 전) 보증금 중위보다 낮게 계약된 셀 비율(%)
출력: work/features.pkl, out/01_변수_요약.csv
"""
import importlib.util
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(EXP))
F3 = os.path.join(ROOT, "History", "03_F_v3_실거래월세지수_11-25")
DATA = os.path.join(ROOT, "02_데이터")
WORK, OUT = os.path.join(EXP, "work"), os.path.join(EXP, "out")
os.makedirs(WORK, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
SIDO = ["서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종", "경기", "강원", "충북", "충남", "전북", "전남", "경북", "경남", "제주"]
months = pd.period_range("2011-01", "2026-09", freq="M")
feat = {}


def put(name, wide):
    """wide: index = Period(월, 그 달까지의 값), columns = 시도 → 결정월 s에는 s−1월 값"""
    feat[name] = wide.reindex(months).shift(1)


# ---------------- G1 규제·대출 ----------------
spec = importlib.util.spec_from_file_location("sgg", os.path.join(ROOT, "01_깃허브원본", "DFMBA", "sgg_codes.py"))
sg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sg)
SMAP = {"서울특별시": "서울", "부산광역시": "부산", "대구광역시": "대구", "인천광역시": "인천", "광주광역시": "광주", "대전광역시": "대전", "울산광역시": "울산",
        "세종특별자치시": "세종", "경기도": "경기", "충청북도": "충북", "충청남도": "충남", "전라북도(현 전북특별자치도)": "전북", "전라남도": "전남",
        "경상북도": "경북", "경상남도": "경남"}
INCHEON = {"중구": ["28125", "28155"], "동구": ["28125"], "서구": ["28275", "28290"]}   # 2026.07 인천 행정구역 개편 후 현재 코드
hist = pd.read_csv(os.path.join(DATA, "0_자료조사", "규제지역_이력_11-29", "규제지역_지정해제_이력.csv"), encoding="utf-8-sig")
hist = hist[hist["구분"].isin(["조정대상", "투기과열"])].copy()
hist["sd"] = hist["시도"].map(SMAP)
hist["eff"] = pd.to_datetime(hist["효력발생일"])


def codes(sd, name):
    n = str(name).replace(" ", "")
    if sd == "인천" and n in INCHEON:
        return INCHEON[n]
    return [k for k, v in sg.SGG.items() if v[0] == sd and (v[1] == n or v[1].startswith(n))]


ev = []
skipped = set()
for _, r in hist.iterrows():
    cs = codes(r["sd"], r["시군구"])
    if not cs:
        skipped.add((r["sd"], r["시군구"]))
    for c in cs:
        ev.append((r["eff"], c, r["구분"], 1 if r["조치"] == "지정" else 0))
ev = pd.DataFrame(ev, columns=["eff", "code", "kind", "on"]).sort_values("eff")
print("건너뛴 이름(하위 지구):", skipped)

rent = pd.read_pickle(os.path.join(F3, "work", "rent_clean.pkl"))[["sido", "sgg", "year"]]
rent["sgg"] = rent["sgg"].astype(str)
rent["sido"] = rent["sido"].astype(str)
cnt = rent.groupby(["year", "sido", "sgg"]).size().rename("n").reset_index()
code_sido = cnt.groupby("sgg")["sido"].first().to_dict()


def ltv(kind, day):
    if kind == "투기과열":
        return 40 if day < pd.Timestamp("2022-12-01") else (50 if day < pd.Timestamp("2025-09-08") else 40)
    if kind == "조정대상":
        if day < pd.Timestamp("2017-07-03"):
            return 70
        if day < pd.Timestamp("2020-03-02"):
            return 60
        return 50 if day < pd.Timestamp("2025-09-08") else 40
    return 70


rows = []
state = {}                                   # code → {"조정대상": 0/1, "투기과열": 0/1}
ei = 0
evs = ev.to_records(index=False)
for p in months:
    end = p.to_timestamp(how="end")
    while ei < len(evs) and pd.Timestamp(evs[ei][0]) <= end:
        _, c, k, on = evs[ei]
        state.setdefault(c, {"조정대상": 0, "투기과열": 0})[k] = on
        ei += 1
    w = cnt[cnt["year"] == p.year - 1] if p.year > 2011 else cnt[cnt["year"] == 2011]
    for sd, g in w.groupby("sido"):
        tot = g["n"].sum()
        any_ = tg = lt = 0.0
        for c, n in zip(g["sgg"], g["n"]):
            s = state.get(c, {"조정대상": 0, "투기과열": 0})
            kind = "투기과열" if s["투기과열"] else ("조정대상" if s["조정대상"] else "비규제")
            any_ += n * (kind != "비규제")
            tg += n * (kind == "투기과열")
            lt += n * ltv(kind, end)
        rows.append((p, sd, any_ / tot * 100, tg / tot * 100, lt / tot))
reg = pd.DataFrame(rows, columns=["P", "sido", "any", "tg", "ltv"])
wide = {c: reg.pivot(index="P", columns="sido", values=c) for c in ("any", "tg", "ltv")}
put("REG_규제비중", wide["any"])
put("REG_투기과열비중", wide["tg"])
put("REG_국면", (wide["any"] > 0).astype(float) + (wide["any"] >= 50).astype(float))
put("REG_규제비중_Δ6", wide["any"] - wide["any"].shift(6))
put("REG_실효LTV", wide["ltv"])

# ---------------- G2 실거래 시차 ----------------
rt = pd.read_pickle(os.path.join(F3, "work", "realtime.pkl"))["T1_실시간"]
rt.index = pd.PeriodIndex([str(i) for i in rt.index], freq="M")
rt = rt.reindex(months)
feat["T1_lag2_3"] = 100 * (rt.shift(2) / rt.shift(5) - 1)
feat["T1_past12"] = 100 * (rt.shift(1) / rt.shift(13) - 1)

# ---------------- G3 심리·수급 지역차 ----------------
for fn, stat, name in (("부동산원_주택시장소비심리지수.csv", None, "SENT_소비심리_지역차"), ("부동산원_수급동향_아파트.csv", "매매수급동향_아파트", "SENT_매매수급_지역차")):
    d = pd.read_csv(os.path.join(DATA, "2_정리자료", fn), encoding="utf-8-sig")
    d = d[d["자치구"].isna()]
    if stat:
        d = d[d["통계명"] == stat]
    w = d.pivot_table(index="연월", columns="광역지자체", values="값")
    w.index = pd.PeriodIndex(w.index, freq="M")
    w = w[[s for s in SIDO if s in w]]
    nat = w["전국"] if "전국" in w else w.mean(axis=1)           # 파일에 전국 행이 없어 17개 시도 평균으로 대신
    put(name, w.sub(nat, axis=0))

# ---------------- G4 역전세 ----------------
SRC = os.path.join(DATA, "1_원자료", "4_임대시장수급전환구조", "V006_아파트전월세실거래_시도별")
js = {}
for s in SIDO:
    d = pd.read_csv(os.path.join(SRC, f"V006_{s}.csv.gz"), usecols=["aptSeq", "deposit", "monthlyRent", "excluUseAr", "_dealYmd"], dtype=str, encoding="utf-8-sig")
    rent_ = pd.to_numeric(d["monthlyRent"].str.replace(",", ""), errors="coerce")
    dep = pd.to_numeric(d["deposit"].str.replace(",", ""), errors="coerce")
    area = pd.to_numeric(d["excluUseAr"], errors="coerce")
    ok = (rent_ == 0) & (dep > 0) & area.between(10, 200)
    x = pd.DataFrame({"cell": d.loc[ok, "aptSeq"] + "_" + (area[ok] * 2).round().astype(int).astype(str),
                      "P": pd.PeriodIndex(d.loc[ok, "_dealYmd"], freq="M"), "y": np.log(dep[ok])})
    W = x.groupby(["P", "cell"])["y"].median().unstack().reindex(months)
    ref = W.shift(21).rolling(7, min_periods=1).median()            # 21~27개월 전 같은 셀 보증금 중위
    both = W.notna() & ref.notna()
    low = ((W < ref) & both).sum(axis=1)
    n = both.sum(axis=1)
    js[s] = (low / n.where(n >= 20) * 100)
    print("역전세", s, "완료", flush=True)
put("JS_역전세비율", pd.DataFrame(js))

pd.to_pickle(feat, os.path.join(WORK, "features.pkl"))
summ = []
for k, w in feat.items():
    v = w.loc["2015-07":"2026-03"]
    summ.append({"변수": k, "결측%": round(v.isna().mean().mean() * 100, 1), "평균": round(np.nanmean(v.values), 2), "표준편차": round(np.nanstd(v.values), 2),
                 "서울 2024.01": round(w.loc["2024-01", "서울"], 2) if "서울" in w else None})
summ = pd.DataFrame(summ)
summ.to_csv(os.path.join(OUT, "01_변수_요약.csv"), index=False, encoding="utf-8-sig")
print(summ.to_string(index=False))
