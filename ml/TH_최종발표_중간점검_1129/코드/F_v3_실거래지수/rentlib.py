"""F_v3 공통 함수: 경로, 헤도닉(셀 고정효과) 지수, 대표단지 지수, 2021.06 단절 보정, 평활."""
import os
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)                       # History\03_F_v3_...
ROOT = os.path.dirname(os.path.dirname(EXP))      # [최종발표] Model_Experiment
RAW = os.path.join(ROOT, "02_데이터", "1_원자료")
WORK = os.path.join(EXP, "work")
OUT = os.path.join(EXP, "out")
NEWDATA = os.path.join(ROOT, "02_데이터", "3_새자료", "실거래월세지수_11-25")
for p in (WORK, OUT, NEWDATA):
    os.makedirs(p, exist_ok=True)

SIDO = ["서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종", "경기", "강원", "충북", "충남", "전북", "전남", "경북", "경남", "제주"]
# 강남지역 = 한강 이남 11개 구 (R-ONE 권역 구분과 같음)
GANGNAM = {"11500", "11470", "11530", "11545", "11560", "11590", "11620", "11650", "11680", "11710", "11740"}
START, END = 201101, 202607      # 전월세전환율(V004)이 2026.07까지
BREAK = 202106                   # 전월세신고제(갱신 표시 시작) 단절월
BASE = 202001                    # 모든 지수 2020.01 = 100
FEATS = ["fl1", "fl2", "fl20", "new0", "new1"]


def months_between(a, b):
    p = pd.period_range(pd.Period(str(a), "M"), pd.Period(str(b), "M"), freq="M")
    return [int(x.strftime("%Y%m")) for x in p]


def hedonic(d, w_extra=None):
    """log(㎡당 환산월세) = 월 효과 + 셀 고정효과 + 층·입주 더미. 셀·월마다 한 표. 반환: 월별 로그 수준(첫 달 0)."""
    d = d.reset_index(drop=True)
    w = 1.0 / d.groupby(["cell", "ym"])["y"].transform("size")
    if w_extra is not None:
        w = w * np.asarray(w_extra, float)
    keep = (d.groupby("cell")["ym"].transform("nunique") >= 2).to_numpy()
    d, w = d[keep].reset_index(drop=True), w[keep].reset_index(drop=True)
    if d["ym"].nunique() < 2:
        return pd.Series(dtype=float)
    mi = pd.Categorical(d["ym"], categories=sorted(d["ym"].unique()))
    ci = pd.Categorical(d["cell"])
    n = len(d)
    rows = np.arange(n)
    M = sp.csr_matrix((np.ones(n), (rows, mi.codes)), shape=(n, len(mi.categories)))
    C = sp.csr_matrix((np.ones(n), (rows, ci.codes)), shape=(n, len(ci.categories)))[:, 1:]
    X = sp.csr_matrix(d[FEATS].to_numpy(float))
    sw = np.sqrt(w.to_numpy(float))
    A = sp.diags(sw) @ sp.hstack([M, C, X]).tocsr()
    b = lsqr(A, d["y"].to_numpy(float) * sw, atol=1e-10, btol=1e-10, iter_lim=10000)[0]
    t = pd.Series(b[: len(mi.categories)], index=np.asarray(mi.categories, int))
    return t - t.iloc[0]


def rep_index(d, K, value_weight=False):
    """대표단지 지수(KB선도 방식): 해마다 직전 해 월세 거래 상위 K개 단지, 그 해 + 직전 12월로 추정, 12월에 연결."""
    out, level = [], 0.0
    for yr in sorted(d["year"].unique())[1:]:
        prev = d[d["year"] == yr - 1]
        top = prev.groupby("apt", observed=True).size().sort_values(ascending=False).index[:K]
        sub = d[d["apt"].isin(top) & ((d["year"] == yr) | (d["ym"] == (yr - 1) * 100 + 12))].reset_index(drop=True)
        if sub["ym"].nunique() < 2 or (sub["ym"] == (yr - 1) * 100 + 12).sum() == 0:
            continue
        wx = None
        if value_weight:  # 단지 가중 = 직전 해 (환산월세 중위 × 거래건수), 단지 안에서는 다시 셀·월 한 표
            v = prev[prev["apt"].isin(top)].groupby("apt", observed=True).agg(p=("req", "median"), c=("req", "size"))
            va = (v["p"] * v["c"]) / (v["p"] * v["c"]).sum()
            napt = sub.groupby("apt", observed=True)["y"].transform("size")
            wx = sub["apt"].map(va).astype(float).to_numpy() / napt.to_numpy() * len(sub) / K
        t = hedonic(sub, wx)
        if t.empty or t.index[0] != (yr - 1) * 100 + 12:
            continue
        t = t + level
        out.append(t.iloc[1:])
        level = t.iloc[-1]
    if not out:
        return pd.Series(dtype=float)
    s = pd.concat(out)
    return s[~s.index.duplicated()]


def fix_break(logs):
    """2021.06 단절: 그 달의 월 변화를 앞뒤 달 변화의 평균으로 바꾼다. 반환 (보정 로그수준, 바꾼 크기 %p)."""
    s = logs.dropna()
    if BREAK not in s.index:
        return logs, np.nan
    d = s.diff()
    i = list(s.index).index(BREAK)
    nb = d.iloc[[i - 1, i + 1]].mean() if 0 < i < len(s) - 1 else 0.0
    jump = d.iloc[i] - nb
    d.iloc[i] = nb
    d.iloc[0] = s.iloc[0]
    return d.cumsum().reindex(logs.index), jump * 100


def to_index(logs):
    """로그 수준 → 2020.01 = 100 지수."""
    s = logs.dropna()
    base = s.get(BASE, s.iloc[0])
    return (100 * np.exp(logs - base)).round(4)


def ma3(ix):
    return ix.rolling(3, min_periods=3).mean()


def kalman(ix):
    """지역수준+추세 칼만 필터. 모수는 2019년 이전으로만 추정, 그 모수로 '그 달까지' 필터링(미래 정보 없음)."""
    from statsmodels.tsa.statespace.structural import UnobservedComponents
    warnings.filterwarnings("ignore")
    y = np.log(ix.dropna())
    tr = y[y.index < 201901]
    if len(tr) < 24:
        return ix * np.nan
    m = UnobservedComponents(tr.values, level="local linear trend").fit(disp=False)
    f = UnobservedComponents(y.values, level="local linear trend").filter(m.params)
    lv = pd.Series(f.filtered_state[0], index=y.index)
    return to_index(lv).reindex(ix.index)
