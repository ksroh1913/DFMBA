# -*- coding: utf-8 -*-
"""
10차 입력 변수 독립 재계산 점검 — 프로젝트 코드(model_values.py·variable_card.py 등)를 쓰지 않고
raw/ 원자료에서 결정 로그(docs/전처리결정로그_10차.csv)의 변환식·공표시차대로 다시 계산해 모형입력표_10차_values.csv 와 비교한다.
실행: python analysis/recheck/indep.py [입력표 CSV]   (raw 위치가 다르면 환경변수 RAW_DIR)
출력: analysis/recheck/독립재계산_비교.csv (변수별 비교 행수, 최대 절대차, 불일치 행수, 값 범위 차이), 화면 요약
"""
import os, sys, re, numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # analysis/recheck/ 기준 저장소 루트
RAW = os.environ.get("RAW_DIR", os.path.join(ROOT, "raw"))
VALUES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "analysis", "output", "모형입력표_10차_values.csv")
OUT = os.path.dirname(os.path.abspath(__file__))
SIDO = ["서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종", "경기", "강원", "충북", "충남", "전북", "전남", "경북", "경남", "제주"]
LONG = {"서울특별시": "서울", "부산광역시": "부산", "대구광역시": "대구", "인천광역시": "인천", "광주광역시": "광주", "대전광역시": "대전", "울산광역시": "울산",
        "세종특별자치시": "세종", "경기도": "경기", "강원도": "강원", "강원특별자치도": "강원", "충청북도": "충북", "충청남도": "충남", "전라북도": "전북",
        "전북특별자치도": "전북", "전라남도": "전남", "경상북도": "경북", "경상남도": "경남", "제주특별자치도": "제주", "제주도": "제주"}
MONTHS = pd.period_range("2005-01", "2026-12", freq="M")
LOG = []
V077_LEVEL = {}


def f(*p):
    import glob
    g = glob.glob(os.path.join(RAW, "*", p[0]))
    assert len(g) == 1, (p, g)
    return g[0]


def sido_of_rone(full):
    if not isinstance(full, str):
        return None
    parts = [q.replace("(구)", "").strip() for q in full.split(">")]
    if len(parts) == 2 and parts[1] in ("계", "소계") and parts[0] in SIDO:
        return parts[0]
    last = parts[-1]
    if last in SIDO and all(q in ("전남광주", "수도권", "비수도권") for q in parts[:-1]):
        return last
    return None


def rone(name, itm=None):
    d = pd.read_csv(f(name), encoding="utf-8-sig", dtype=str)
    if itm:
        d = d[d.ITM_NM == itm]
    d["sido"] = d.CLS_FULLNM.map(sido_of_rone)
    d = d[d.sido.notna()].copy()
    d["old"] = d.CLS_FULLNM.str.contains(r"\(구\)")
    d["m"] = pd.PeriodIndex(pd.to_datetime(d.WRTTIME_IDTFR_ID, format="%Y%m"), freq="M")
    d["v"] = pd.to_numeric(d.DTA_VAL, errors="coerce")
    dup = d.groupby(["m", "sido"]).size()
    if (dup > 1).any():   # 같은 달·시도에 신·구 이름이 겹치면 신 이름 우선
        LOG.append(f"{name}: 같은 달·시도 중복 {int((dup > 1).sum())}건 → (구) 아닌 행 우선")
        d = d.sort_values("old").drop_duplicates(["m", "sido"])
    return d.pivot(index="m", columns="sido", values="v").reindex(index=MONTHS, columns=SIDO)


GJ_GU = {"12210", "12240", "12270", "12300", "12330"}   # 전남광주통합특별시 안의 옛 광주광역시 5개 구 (동·서·남·북·광산)


def split_gj(d):
    """2026-07 부터 KOSIS 가 광주·전남을 '전남광주통합특별시'(코드 12) 하나로 낸다 → 옛 광주 5개 구 합 = 광주, 통합 합계 − 광주 = 전남"""
    if "C1" not in d.columns or not (d.C1 == "12").any():
        return d
    keys = [c for c in d.columns if c not in ("C1", "C1_NM", "DT", "C1_NM_ENG", "LST_CHN_DE")]
    v = pd.to_numeric(d.DT, errors="coerce")
    tot = d[d.C1 == "12"].assign(v=v).groupby(keys, dropna=False).v.sum()
    gj = d[d.C1.isin(GJ_GU)].assign(v=v).groupby(keys, dropna=False).v.sum()
    add = []
    for nm, s in (("광주광역시", gj), ("전라남도", tot - gj.reindex(tot.index).fillna(0))):
        a = s.rename("DT").reset_index(); a["C1_NM"] = nm; a["C1"] = "x"; a["DT"] = a["DT"].astype(str); add.append(a)
    LOG.append(f"{d.TBL_ID.iloc[0] if 'TBL_ID' in d.columns else ''}: 전남광주통합특별시 {int((d.C1=='12').sum())}행을 광주(5개 구)·전남(나머지)으로 나눔")
    return pd.concat([d[d.C1 != "12"]] + add, ignore_index=True)


def kosis(name, itm=None, c1="C1_NM", where=None, freq="M"):
    d = split_gj(pd.read_csv(f(name), encoding="utf-8-sig", dtype=str))
    if itm:
        d = d[d.ITM_NM == itm]
    for k, v in (where or {}).items():
        d = d[d[k] == v]
    d["sido"] = d[c1].map(lambda s: LONG.get(s, s if s in SIDO else None))
    d = d[d.sido.notna()].copy()
    d["v"] = pd.to_numeric(d.DT, errors="coerce")
    if freq == "M":
        d["m"] = pd.PeriodIndex(pd.to_datetime(d.PRD_DE, format="%Y%m"), freq="M")
    elif freq == "A":
        d["m"] = d.PRD_DE.astype(int)
    if d.duplicated(["m", "sido"]).any():
        LOG.append(f"{name}: 중복 {int(d.duplicated(['m','sido']).sum())}건(첫 행 사용)"); d = d.drop_duplicates(["m", "sido"])
    p = d.pivot(index="m", columns="sido", values="v")
    return p.reindex(index=MONTHS, columns=SIDO) if freq == "M" else p.reindex(columns=SIDO)


def ecos(name, **flt):
    d = pd.read_csv(f(name), encoding="utf-8-sig", dtype=str)
    for k, v in flt.items():
        d = d[d[k] == v]
    d["v"] = pd.to_numeric(d.DATA_VALUE, errors="coerce")
    return d


def ecos_m(name, **flt):
    d = ecos(name, **flt)
    s = pd.Series(d.v.values, index=pd.PeriodIndex(pd.to_datetime(d.TIME, format="%Y%m"), freq="M"))
    assert not s.index.duplicated().any(), name
    return s.reindex(MONTHS)


def ecos_q(name, **flt):
    d = ecos(name, **flt)
    q = pd.PeriodIndex(d.TIME.str.replace("Q", "-Q"), freq="Q")
    return pd.Series(d.v.values, index=q).sort_index()


def nat(s):   # 전국 단일 계열을 17개 시도에 복사
    return pd.DataFrame({r: s for r in SIDO}).reindex(MONTHS)


def lag(X, L):  # 결정월 t 의 값 = 월 t−L 의 값
    return X.shift(L)


def ld(X, k):
    return 100 * (np.log(X) - np.log(X.shift(k)))


def step_annual(A, lagm=12):
    """연 y 값을 y년 12월에 두고 공표시차 lagm → 결정월 (y년 12월 + lagm) 부터 다음 값까지 유지"""
    out = pd.DataFrame(index=MONTHS, columns=A.columns, dtype=float)
    for y in A.index:
        m = pd.Period(f"{y}-12", "M") + lagm
        if m in out.index:
            out.loc[m] = A.loc[y].values
    return out.ffill()


def step_q(s, lagm):
    """분기 q 값을 분기 끝 달에 두고 공표시차 lagm → 결정월 (끝 달 + lagm) 부터 다음 값까지 유지"""
    out = pd.Series(np.nan, index=MONTHS)
    for q, v in s.items():
        m = q.asfreq("M", "end") + lagm
        if m in out.index:
            out[m] = v
    return nat(out.ffill())


def build():
    V = {}
    pop = kosis("V009_*.csv", "총인구수"); hh = kosis("V010_*.csv", "세대수")
    V["V009"] = lag(ld(pop, 12), 1)
    V["V010"] = lag(ld(hh, 12), 1)
    a = split_gj(pd.read_csv(f("V011_*.csv"), encoding="utf-8-sig", dtype=str))
    a["sido"] = a.C1_NM.map(lambda s: LONG.get(s)); a = a[a.sido.notna()]
    a["m"] = pd.PeriodIndex(pd.to_datetime(a.PRD_DE, format="%Y%m"), freq="M"); a["v"] = pd.to_numeric(a.DT, errors="coerce")
    tot = a[a.C2_NM == "계"].pivot(index="m", columns="sido", values="v")
    ages = [f"{k}세" for k in range(20, 40)]
    assert set(ages) <= set(a.C2_NM), sorted(set(a.C2_NM))
    yng = a[a.C2_NM.isin(ages)].groupby(["m", "sido"]).v.sum().unstack()
    sh = (100 * yng / tot).reindex(index=MONTHS, columns=SIDO)
    V["V011"] = lag(sh - sh.shift(12), 1)
    mig = kosis("V012_*.csv", "순이동")
    V["V012"] = lag(mig / pop * 1000, 1)
    emp = kosis("V013_고용률취업자_시도월별*.csv", "고용률")
    V["V013"] = lag(emp - emp.shift(12), 1)
    g = kosis("V015_V017_*.csv", "1인당 지역내총생산", freq="A"); inc = kosis("V015_V017_*.csv", "1인당 가계총처분가능소득", freq="A")
    V["V015"] = step_annual(100 * (np.log(g) - np.log(g.shift(1))))
    V["V017"] = step_annual(100 * (np.log(inc) - np.log(inc.shift(1))))
    # 공급: 인허가는 누계 → 월값
    def zfill(X):
        ok = X.notna().any(axis=1); last = X.index[ok].max(); first = X.index[ok].min()
        return X.loc[first:last].fillna(0).reindex(MONTHS)
    perm = zfill(kosis("V021_*.csv", "인허가실적"))
    yrs = perm.index.year
    mon = perm.copy()
    for y in sorted(set(yrs)):
        idx = perm.index[yrs == y]
        blk = perm.loc[idx]
        mon.loc[idx] = blk.diff().fillna(blk)    # 1월은 누계 그대로
    s12 = mon.rolling(12).sum()
    V["V021"] = lag(np.log1p(s12 / hh * 1000), 1)
    st = zfill(kosis("V022_*.csv", "착공실적")); S = st.rolling(12).sum()
    V["V022"] = lag((100 * (S / S.shift(12) - 1)).replace([np.inf, -np.inf], np.nan), 1)   # 전년 12개월 합이 0 이면 정의 안 됨
    cp = zfill(kosis("V023_*.csv", "사용검사실적"))
    V["V023"] = lag(cp.rolling(12).sum() / hh * 1000, 1)
    un = rone("V038_*.csv"); u = un / hh * 1000
    V["V038"] = lag(u - u.shift(3), 1)
    br = kosis("V072_*.csv", "보급률(다가구 구분거처 반영)", freq="A")
    V["V072"] = step_annual(br)
    # V077 임대주택 공급(공공+민간): 연도별로 바뀐 표를 이어 붙임 — 2012~2019 5560 합계, 2020~2021 6826 전체 합, 2022 7141 전체 합, 2023 7163·2024 7174 총계
    def ann(name, flt=None, all_sum=False):
        d = split_gj(pd.read_csv(f(name), encoding="utf-8-sig", dtype=str)); d["v"] = pd.to_numeric(d.DT, errors="coerce")
        for k, val in (flt or {}).items():
            d = d[d[k] == val]
        d["sido"] = d.C1_NM.map(lambda s: LONG.get(s)); d = d[d.sido.notna()]
        return d.groupby(["PRD_DE", "sido"]).v.sum(min_count=1).unstack().rename(index=int)
    A = pd.concat([ann("V077_임대주택건설공급현황_DT_MLTM_5560.csv"), ann("V077_임대주택공급현황_공공민간_DT_MLTM_6826.csv"),
                   ann("V077_임대주택공급현황_공공민간_DT_MLTM_7141.csv"),
                   ann("V077_임대주택공급현황_공공민간_DT_MLTM_7163.csv", {"C2_NM": "임대주택 총계 (공공+민간)", "C3_NM": "총계", "ITM_NM": "총계"}),
                   ann("V076_임대주택공급현황_공공민간_DT_MLTM_7174.csv", {"C2_NM": "임대주택 총계 (공공+민간)", "C3_NM": "총계", "ITM_NM": "총계"})]).sort_index().reindex(columns=SIDO)
    assert not A.index.duplicated().any()
    V["V077"] = step_annual(100 * (np.log(A) - np.log(A.shift(1))))
    V077_LEVEL.update(A.sum(axis=1).to_dict())
    # V024 서울 구 주거용 신축허가(동수) — 서울시 합계, 서울만
    d = pd.read_csv(f("V024_*.csv"), encoding="utf-8-sig", dtype=str); d = d[(d.ITM_NM == "동수") & (d.C1_NM == "서울시")]
    a = pd.Series(pd.to_numeric(d.DT).values, index=d.PRD_DE.astype(int)).sort_index()
    g24 = pd.DataFrame({"서울": 100 * (np.log(a) - np.log(a.shift(1)))}).reindex(columns=SIDO)
    V["V024"] = step_annual(g24)
    # 타깃: 월세통합가격지수 R
    R = rone("V001_월세통합가격지수_*.csv")
    def tg(name, X):
        V[name] = X
    tg("R_last", R.shift(1))
    for k in (1, 3, 6):
        tg(f"past{k}", 100 * (R.shift(1) / R.shift(1 + k) - 1))
    for h in (3, 6):
        G = 100 * (R.shift(-(h - 1)) / R.shift(1) - 1)
        tg(f"G{h}", G)
        full = G.notna().all(axis=1)
        tg(f"r{h}", G.sub(G.mean(axis=1), axis=0).where(full, np.nan))
    # 가격·수급 (R-ONE)
    V["V002"] = lag(ld(rone("V002_*.csv"), 12), 1)
    jr = rone("V003_*.csv"); V["V003"] = lag(jr - jr.shift(3), 1)
    V["V004"] = lag(rone("V004_*.csv"), 2)
    V["V026"] = lag(ld(rone("V026_*.csv"), 3), 1)
    V["V031"] = lag(rone("V031_*.csv") - 100, 1)
    V["V036"] = lag(ld(rone("V036_*.csv", "동(호)수"), 12), 1)
    V["V035"] = lag(ld(rone("V035_*.csv", "동(호)수"), 12), 1)
    V["V005"] = lag(rone("V005_V033_*.csv") - 100, 1)
    js = rone("V032_*.csv"); V["V032"] = lag(js - js.shift(3), 1)
    V["V037"] = lag(rone("V037_*.csv") - 100, 1)
    # ECOS
    d = ecos("V050_*.csv"); d["m"] = pd.PeriodIndex(pd.to_datetime(d.TIME, format="%Y%m"), freq="M")
    d["sido"] = d.ITEM_NAME2.map(lambda s: s if s in SIDO else LONG.get(s))
    L50 = d.pivot(index="m", columns="sido", values="v").reindex(index=MONTHS, columns=SIDO)
    V["V050"] = lag(ld(L50, 12), 2)
    for k, nm, L in (("V056", "V056_*.csv", 1), ("V057", "V057_*.csv", 1), ("V059", "V059_*.csv", 1)):
        s = ecos_m(nm); V[k] = lag(nat(s - s.shift(3)), L)
    q = ecos_q("V060_*.csv"); V["V060_로그대로(-2)"] = step_q(q, -2); V["V060_분기끝(0)"] = step_q(q, 0)
    s = ecos_m("V069_예금취급기관_가계대출_*.csv"); V["V069"] = lag(nat(s - s.shift(3)), 2)
    s = ecos_m("V071_*.csv"); V["V071"] = lag(nat(ld(s, 12)), 2)
    cs = {k: ecos_m(f"V06{n}_*.csv") for k, n in (("서울", 1), ("6대광역시", 2), ("기타도시", 3))}
    six = ["부산", "대구", "인천", "광주", "대전", "울산"]
    V["V061"] = pd.DataFrame({r: (cs["서울"] if r == "서울" else cs["6대광역시"] if r in six else cs["기타도시"]) - 100 for r in SIDO}).reindex(MONTHS)
    for k, nm, op, L in (("V043", "V043_*.csv", "d3", 0), ("V044", "V044_*.csv", "d3", 0), ("V045", "V045_*.csv", "d3", 0),
                         ("V046", "V046_*.csv", "ld12", 2), ("V048", "V048_*.csv", "ld12", 1), ("V064", "V064_*.csv", "ld3", 0),
                         ("V067", "V067_*.csv", "m100", 1), ("V070", "V070_*.csv", "ld12", 1)):
        s = ecos_m(nm)
        t = {"d3": s - s.shift(3), "ld12": ld(s, 12), "ld3": ld(s, 3), "m100": s - 100}[op]
        V[k] = lag(nat(t), L)
    q = ecos_q("V047_*.csv"); V["V047"] = step_q(100 * (np.log(q) - np.log(q.shift(4))), 2)
    q = ecos_q("V049_*.csv"); V["V049"] = step_q(100 * (np.log(q) - np.log(q.shift(4))), 3)
    # V066 임금총액: 9차(KOSIS)+10차+11차(ECOS) 단순 이어붙임 (겹치는 달 없음)
    k9 = pd.read_csv(f("V066_임금총액_산업9차_*.csv"), encoding="utf-8-sig", dtype=str)
    s9 = pd.Series(pd.to_numeric(k9.DT).values, index=pd.PeriodIndex(pd.to_datetime(k9.PRD_DE, format="%Y%m"), freq="M"))
    s10, s11 = ecos_m("V066_임금총액_산업10차_*.csv").dropna(), ecos_m("V066_임금총액_산업11차_*.csv").dropna()
    w = pd.concat([s9, s10, s11]).sort_index(); assert not w.index.duplicated().any()
    w = w.reindex(MONTHS); V["V066"] = lag(nat(w - w.shift(3)), 2)
    u = pd.read_csv(f("V078_*.csv"), encoding="utf-8-sig")
    s = pd.Series(u.Demand_index.values, index=pd.PeriodIndex(pd.to_datetime(u.Month.astype(str), format="%b-%y"), freq="M")).reindex(MONTHS).fillna(0)
    V["V078"] = nat(s.rolling(12).sum())
    # V074 가계동향 소득: 구계열(~2019Q4?)·신계열 — 같은 분기는 신계열 우선 대신 '연결'(구계열 기간은 구계열로, 증가율은 각 계열 안에서)
    o = pd.read_csv(f("V074_가계동향_도시2인이상_소득_*.csv"), encoding="utf-8-sig", dtype=str)
    n = pd.read_csv(f("보완_V074_가계동향_신계열_KOSIS.csv"), encoding="utf-8-sig", dtype=str)
    def qs(d):
        return pd.Series(pd.to_numeric(d.DT).values, index=pd.PeriodIndex([pd.Period(f"{p[:4]}Q{int(p[4:])}", "Q") for p in d.PRD_DE], freq="Q")).sort_index()
    so, sn = qs(o), qs(n)
    go, gn = 100 * (np.log(so) - np.log(so.shift(4))), 100 * (np.log(sn) - np.log(sn.shift(4)))
    ov = [q for q in sn.index if q.year == 2019 and q in so.index]
    ratio = float((sn[ov] / so[ov]).mean())
    lvl = pd.concat([so[so.index <= pd.Period("2018Q4", "Q")] * ratio, sn[sn.index >= pd.Period("2019Q1", "Q")]]).sort_index()
    V["V074_수준연결"] = step_q(100 * (np.log(lvl) - np.log(lvl.shift(4))), 2)
    V["V074_계열안증가율"] = step_q(gn.combine_first(go), 2)
    LOG.append(f"V074: 2019 겹침 {len(ov)}개 분기, 평균 비율(신/구) {ratio:.4f}")
    return V


def compare(V):
    v = pd.read_csv(VALUES, encoding="utf-8-sig")
    v["m"] = pd.PeriodIndex(v["결정월"], freq="M")
    rows = []
    for k, X in V.items():
        key = k.split("_")[0]
        cols = [k] if k in v.columns else [c for c in v.columns if c.startswith(key + "_")]
        if not cols:
            rows.append(dict(변수=k, 상태="입력표에 없음")); continue
        c = cols[0]
        long = X.stack(dropna=False).rename("mine").reset_index(); long.columns = ["m", "region", "mine"]
        m = v[["m", "region", c]].merge(long, on=["m", "region"], how="left")
        both = m[c].notna() & m.mine.notna()
        diff = (m.loc[both, c] - m.loc[both, "mine"]).abs()
        tol = 1e-6 * (1 + m.loc[both, c].abs())
        bad = m[both][diff > tol]
        rows.append(dict(변수=k, 열=c[:40], 입력표_값있음=int(m[c].notna().sum()), 재계산_값있음=int(m.mine.notna().sum()), 둘다=int(both.sum()),
                         입력표만=int((m[c].notna() & m.mine.isna()).sum()), 재계산만=int((m[c].isna() & m.mine.notna()).sum()),
                         최대절대차=float(diff.max()) if len(diff) else np.nan, 불일치행=int(len(bad)),
                         불일치_첫월=str(bad.m.min()) if len(bad) else "", 불일치_예=(f"{bad.iloc[0]['region']} {bad.iloc[0]['m']} 입력표={bad.iloc[0][c]:.4f} 재계산={bad.iloc[0]['mine']:.4f}" if len(bad) else "")))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    V = build()
    R = compare(V)
    R.to_csv(os.path.join(OUT, "독립재계산_비교.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    print(R.drop(columns=["열"]).to_string(index=False))
    print("\n".join(LOG)); print("V077 전국(17시도) 합:", {k: int(v) for k, v in V077_LEVEL.items()})
