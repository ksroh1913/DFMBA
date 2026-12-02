# -*- coding: utf-8 -*-
"""
정책기조지수 v2 — 수단별 하위지수(대출·세제·청약·임대차) + 지역규제(시도별)를 합친 지역별 정책기조지수, 그리고 사전 점검.
입력  raw/_policy/policy_events_v2.csv (사건 66건: 발표일, 시행일, 수단, 방향 ±1, 강도 1~3)
      raw/_policy/policy_supply_v2.csv (공급 대책 발표: 건수로만 셈)
      analysis/output/정책변수/규제지역_시도_월별.csv (build_policy_vars.py 출력)
점수  사건 점수 = 방향 × 강도.  하위지수 = 2016-01 부터의 누적 합(그 달 말일까지 발표된 것).  전국 기조 = 네 하위지수의 합.
      지역규제 점수(시도·월) = 3 × 규제단계 평균(0~3) + 2 × 토지거래허가 비중  → 시도의 모든 시군구가 투기지역이면 9, 토허까지면 11
      지역별 정책기조 = 전국 기조 + 지역규제 점수   (규제지역 지정·해제는 전국 하위지수에 넣지 않아 두 번 세지 않음)
출력  analysis/output/정책변수/정책기조v2_전국_월별.csv, 정책기조v2_시도_월별.csv, 상관분석v2_시도.csv
"""
import argparse, os, os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import ANALYSIS_OUTPUT_DIR as A, RAW_DIR
SRC = os.path.join(RAW_DIR, "_policy"); O = os.path.join(A, "정책변수")
MONTHS = pd.period_range("2016-01", "2026-10", freq="M"); KINDS = ["대출", "세제", "청약", "임대차"] + [k for k in os.environ.get("EXTRA_KINDS", "").split(",") if k]   # 민감도: EXTRA_KINDS=규제지역,공급
_ap = argparse.ArgumentParser(); _ap.add_argument("--events", help="사건 목록 CSV (기본 policy_events_v2.csv). 정책사건_LLM초안.csv 를 주면 검토상태가 승인·수정인 행만 쓴다")
_ap.add_argument("--tag", default="", help="출력 파일 이름 뒤에 붙일 표시(예: _llm)"); _args = _ap.parse_args()
E = pd.read_csv(_args.events or os.path.join(SRC, "policy_events_v2.csv"), encoding="utf-8-sig")
if "검토상태" in E.columns:
    n0 = len(E); E = E[E["검토상태"].isin(["승인", "수정"])].copy(); print(f"LLM 초안 {n0}행 중 승인·수정 {len(E)}행 사용")
    if E.empty: sys.exit("승인·수정된 행이 없습니다. 정책사건_LLM초안.csv 의 검토상태 열을 채워 주세요.")
    if "제안_방향" in E.columns:                     # 검토표(정책사건_검토표_v1.csv): 제안_방향·제안_강도가 최종값
        E["방향"] = E["제안_방향"].astype(int); E["강도"] = E["제안_강도"].astype(int)
E["시행일"] = E["시행일"].where(E["시행일"].astype(str).str.len() >= 8, np.nan)
E["점수"] = E["방향"] * E["강도"]; E["월"] = pd.to_datetime(E["발표일"]).dt.to_period("M")
E["시행월"] = pd.to_datetime(E["시행일"].fillna(E["발표일"])).dt.to_period("M")
SUP = pd.read_csv(os.path.join(SRC, "policy_supply_v2.csv"), encoding="utf-8-sig"); SUP["월"] = pd.to_datetime(SUP["발표일"]).dt.to_period("M")
N = pd.DataFrame(index=MONTHS)
for k in KINDS:
    e = E[E.수단 == k]
    flow = e.groupby("월")["점수"].sum().reindex(MONTHS, fill_value=0)
    N[f"기조_{k}"] = flow.cumsum(); N[f"기조_{k}_변화12"] = flow.rolling(12, min_periods=1).sum(); N[f"기조_{k}_변화6"] = flow.rolling(6, min_periods=1).sum()
    N[f"기조_{k}_시행기준_변화12"] = e.groupby("시행월")["점수"].sum().reindex(MONTHS, fill_value=0).rolling(12, min_periods=1).sum()
N["기조_전국"] = N[[f"기조_{k}" for k in KINDS]].sum(axis=1)
N["기조_전국_변화12"] = N[[f"기조_{k}_변화12" for k in KINDS]].sum(axis=1); N["기조_전국_변화6"] = N[[f"기조_{k}_변화6" for k in KINDS]].sum(axis=1)
tot = E.groupby("월")["점수"].agg(강화=lambda s: s[s > 0].sum(), 완화=lambda s: -s[s < 0].sum()).reindex(MONTHS, fill_value=0)
N["강화점수_최근12"] = tot["강화"].rolling(12, min_periods=1).sum(); N["완화점수_최근12"] = tot["완화"].rolling(12, min_periods=1).sum()
N["사건수_최근12"] = E.groupby("월").size().reindex(MONTHS, fill_value=0).rolling(12, min_periods=1).sum()
N["공급발표_최근12"] = SUP.groupby("월").size().reindex(MONTHS, fill_value=0).rolling(12, min_periods=1).sum()
N.index.name = "연월"; Nn = N.reset_index(); Nn["연월"] = Nn["연월"].astype(str)
Nn.to_csv(os.path.join(O, f"정책기조v2_전국_월별{_args.tag}.csv"), index=False, encoding="utf-8-sig")

Z = pd.read_csv(os.path.join(O, "규제지역_시도_월별.csv"), encoding="utf-8-sig")
Z["지역규제_점수"] = 3 * Z["규제단계_평균"] + 2 * Z["토허_비중"]
Z = Z.sort_values(["시도", "연월"]); Z["지역규제_변화12"] = Z.groupby("시도")["지역규제_점수"].diff(12); Z["지역규제_변화6"] = Z.groupby("시도")["지역규제_점수"].diff(6)
R = Z[["시도", "연월", "지역규제_점수", "지역규제_변화12", "지역규제_변화6"]].merge(Nn, on="연월")
R["지역기조"] = R["기조_전국"] + R["지역규제_점수"]; R["지역기조_변화12"] = R["기조_전국_변화12"] + R["지역규제_변화12"]; R["지역기조_변화6"] = R["기조_전국_변화6"] + R["지역규제_변화6"]
R.to_csv(os.path.join(O, f"정책기조v2_시도_월별{_args.tag}.csv"), index=False, encoding="utf-8-sig")
print("사건", len(E), "건 ·", E.groupby("수단").size().to_dict(), "· 사건 있는 달", E.월.nunique())
print(Nn.set_index("연월").loc[["2017-12", "2019-12", "2020-12", "2021-12", "2022-12", "2023-12", "2024-12", "2025-12", "2026-10"], [f"기조_{k}" for k in KINDS] + ["기조_전국"]].to_string())
print(R[R.연월 == "2020-12"].set_index("시도")["지역기조"].round(1).to_dict())

# ------------------------------------------------------------ 사전 점검 (결정월 T ← T−1월 말 상태)
def shift1(ym): return (pd.Period(ym, "M") + 1).strftime("%Y-%m")
R["결정월"] = R["연월"].map(shift1); R = R.rename(columns={"시도": "region"}).drop(columns="연월")
M = pd.read_csv(os.path.join(A, "모형입력표_10차_values_rtmsin_v3.csv"), encoding="utf-8-sig")
P1 = pd.read_csv(os.path.join(O, "정책기조지수_월별.csv"), encoding="utf-8-sig"); P1["결정월"] = P1["연월"].map(shift1)
P1 = P1[["결정월", "정책기조_변화12", "강화발표_최근12"]].rename(columns={"정책기조_변화12": "(v1)정책기조_변화12", "강화발표_최근12": "(v1)강화발표_최근12"})
D = M.merge(R, on=["region", "결정월"]).merge(P1, on="결정월"); D = D[D.G6.notna() & D.past6.notna()]
V078 = [c for c in M.columns if c.startswith("V078")][0]
def dm(s, key): return s - s.groupby(key).transform("mean")
def resid(y, X):
    X = np.column_stack([np.ones(len(X)), X]); return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
VARS = ["(v1)정책기조_변화12", "(v1)강화발표_최근12", V078, "기조_전국_변화12", "기조_전국_변화6", "강화점수_최근12", "완화점수_최근12", "공급발표_최근12"] + \
       [f"기조_{k}_변화12" for k in KINDS] + [f"기조_{k}_시행기준_변화12" for k in KINDS] + [f"기조_{k}" for k in KINDS] + ["기조_전국", "지역규제_점수", "지역규제_변화12", "지역기조", "지역기조_변화12", "지역기조_변화6"]
rows = []
for nm, d in (("전체", D), ("평가기간", D[D.결정월 >= "2021-01"])):
    for v in VARS:
        q = d[[v, "G6", "past1", "past3", "past6", "region", "결정월"]].dropna()
        if q[v].std() == 0: continue
        AR = np.column_stack([dm(q[c], q.region).values for c in ("past1", "past3", "past6")])
        ex, ey = resid(dm(q[v], q.region).values, AR), resid(dm(q.G6, q.region).values, AR)
        r = dict(기간=nm, 변수=v[:24], N=len(q), 상관_앞으로6개월=dm(q[v], q.region).corr(dm(q.G6, q.region)), 편상관_AR통제=np.corrcoef(ex, ey)[0, 1],
                 상관_급등=dm(q[v], q.region).corr(dm((q.G6 >= 1).astype(float), q.region)), 상관_급락=dm(q[v], q.region).corr(dm((q.G6 <= -1).astype(float), q.region)))
        a, b = dm(dm(q[v], q.region), q.결정월), dm(dm(q.G6, q.region), q.결정월)
        r["같은달_지역간"] = a.corr(b) if a.std() > 1e-9 else np.nan
        rows.append(r)
T = pd.DataFrame(rows); T.to_csv(os.path.join(O, f"상관분석v2_시도{_args.tag}.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250); pd.set_option("display.unicode.east_asian_width", True)
W = T.pivot(index="변수", columns="기간", values=["상관_앞으로6개월", "편상관_AR통제", "상관_급등", "상관_급락", "같은달_지역간"]).reindex([v[:24] for v in VARS])
print(W.round(2).to_string())
# 하위지수 네 개를 한꺼번에 넣었을 때 AR 대비 설명력 증가
for nm, d in (("전체", D), ("평가기간", D[D.결정월 >= "2021-01"])):
    q = d.dropna(subset=[f"기조_{k}_변화12" for k in KINDS] + ["지역규제_변화12", "past1", "past3", "past6"])
    y = dm(q.G6, q.region).values; AR = np.column_stack([dm(q[c], q.region).values for c in ("past1", "past3", "past6")])
    def r2(X): return 1 - resid(y, X).var() / y.var()
    X4 = np.column_stack([AR] + [dm(q[f"기조_{k}_변화12"], q.region).values for k in KINDS]); X5 = np.column_stack([X4, dm(q["지역규제_변화12"], q.region).values])
    X1 = np.column_stack([AR, dm(q["기조_전국_변화12"], q.region).values]); Xv1 = np.column_stack([AR, dm(q["(v1)정책기조_변화12"], q.region).values])
    print(f"[{nm}] 지역내 R²: AR만 {r2(AR):.3f} · +v1 변화12 {r2(Xv1):.3f} · +v2 전국 변화12 {r2(X1):.3f} · +v2 하위 4개 {r2(X4):.3f} · +지역규제 변화12 {r2(X5):.3f}")
