# -*- coding: utf-8 -*-
"""
[탐색] 네이버 검색트렌드(V079 전국·V080 시도)가 6개월 뒤 월세 변화(G6)를 앞서 움직이는지 확인

입력  raw/5_시장과열단기트리거/V079_네이버검색트렌드_전국.csv  (collect/collect_naver_trend.py)
      raw/5_시장과열단기트리거/V080_네이버검색트렌드_시도.csv
      analysis/output/모형입력표_10차_values.csv            (타깃 G6, 비교용 V037 소비심리지수)
출력  analysis/output/naver_trend_eda_leadlag.csv          (변수·변환·시차별 상관)
      analysis/output/naver_trend_eda_series.csv           (변환된 월별 계열, 모형 입력 후보)
      analysis/output/그림_10차/naver_trend_*.png

변환 (ratio 는 요청 안 최댓값=100 상댓값이라 수준은 쓰지 않고, 스케일 상수가 소거되는 형태만 사용)
  Δ12log  = log(ratio_t) − log(ratio_{t−12})      전년동월비(계절성 제거, 주 후보)
  Δ3log   = log(ratio_t) − log(ratio_{t−3})       단기 변화
  dev12   = log(ratio_t) − mean(log ratio_{t−12..t−1})  최근 1년 평균 대비 이탈
  월세비중 = 월세/(월세+전세)  (요청 B 안 두 그룹, 수준 사용 가능) 와 그 Δ12
  시도상대 = 시도 Δ12log − 전국(월세_일반) Δ12log   지역 고유 관심 변화

시차 해석  결정월 t 의 검색값과 G6_t(= t→t+6 월세 변화율)의 상관이 '시차 0'. 시차 k 는 x_{t−k} 와 G6_t.
구간      전체(2017-01~) 와, 4년 창 평가가 시작되는 2019-12 이전 구간(학습 행으로만 쓰인 기간)을 나눠 본다.
          데이터가 2016-01 부터라 10차의 '2017-12 이전 탐색창' 규칙은 지킬 수 없음 → 최종 판단은 롤링 평가의
          있을 때/없을 때 비교로 한다(그 평가는 구조상 미래정보가 없음).

사용법  python analysis/naver_trend_eda.py
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import ANALYSIS_OUTPUT_DIR, raw_path  # noqa: E402

VALUES = os.path.join(ANALYSIS_OUTPUT_DIR, "모형입력표_10차_values.csv")
FIG_DIR = os.path.join(ANALYSIS_OUTPUT_DIR, "그림_10차")
V037 = "V037_주택시장소비심리지수_수준−100"
EVAL_START = "2019-12"          # 4년 창 h=6 평가 시작월 (10차)
LEADS = range(0, 13)


def _font():
    import matplotlib
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ["Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "Noto Serif CJK KR",
                 "Noto Serif CJK JP", "AppleGothic"]:
        if cand in names:
            matplotlib.rcParams["font.family"] = cand
            break
    matplotlib.rcParams["axes.unicode_minus"] = False


# --------------------------------------------------------------------------- 적재
def load_national():
    p = raw_path("naver", "search_trend_national")
    d = pd.read_csv(p, encoding="utf-8-sig")
    wide = d.pivot_table(index="연월", columns="그룹", values="ratio").sort_index()
    return wide


def load_sido():
    p = raw_path("naver", "search_trend_sido")
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p, encoding="utf-8-sig")
    return d.pivot_table(index="연월", columns="광역지자체", values="ratio").sort_index()


def load_target():
    v = pd.read_csv(VALUES, encoding="utf-8-sig")
    v = v[v["구간"] == "분석"][["region", "결정월", "G6", V037]]
    panel = v.rename(columns={"결정월": "연월"})
    nat = panel.groupby("연월").agg(G6=("G6", "mean"), V037=(V037, "mean"))   # 17개 시도 단순평균
    return panel, nat


# --------------------------------------------------------------------------- 변환
def transforms(s, name):
    s = s.replace(0, np.nan).astype(float)
    ls = np.log(s)
    out = pd.DataFrame({
        f"{name}__Δ12log": ls - ls.shift(12),
        f"{name}__Δ3log": ls - ls.shift(3),
        f"{name}__dev12": ls - ls.shift(1).rolling(12).mean(),
    })
    return out


def build_national_features(wide):
    feats = [transforms(wide[c], c) for c in wide.columns if c not in ("월세", "전세")]
    if {"월세", "전세"} <= set(wide.columns):
        share = wide["월세"] / (wide["월세"] + wide["전세"])
        feats.append(pd.DataFrame({"월세비중__수준": share, "월세비중__Δ12": share - share.shift(12)}))
    return pd.concat(feats, axis=1)


def build_sido_features(sw, nat_feats):
    rows = []
    base = nat_feats.get("월세_일반__Δ12log")
    for sido in sw.columns:
        t = transforms(sw[sido], "시도검색")
        if base is not None:
            t["시도검색__상대Δ12"] = t["시도검색__Δ12log"] - base.reindex(t.index)
        t["region"] = sido
        rows.append(t.reset_index())
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------- 상관
def leadlag(x, y, leads=LEADS):
    """x_{t−k} 와 y_t 의 상관. x, y 는 같은 월 인덱스의 Series."""
    out = {}
    for k in leads:
        xs = x.shift(k)
        m = xs.notna() & y.notna()
        out[k] = np.corrcoef(xs[m], y[m])[0, 1] if m.sum() >= 24 else np.nan
    return out


def partial_corr(x, y, z):
    """z(소비심리)를 뺀 뒤 x 와 y 의 상관 (x·y 를 각각 z 에 회귀한 잔차끼리)."""
    m = x.notna() & y.notna() & z.notna()
    if m.sum() < 24:
        return np.nan
    X = np.column_stack([np.ones(m.sum()), z[m]])
    rx = x[m] - X @ np.linalg.lstsq(X, x[m], rcond=None)[0]
    ry = y[m] - X @ np.linalg.lstsq(X, y[m], rcond=None)[0]
    return np.corrcoef(rx, ry)[0, 1]


def national_table(feats, nat):
    df = feats.join(nat, how="inner")
    rows = []
    for col in feats.columns:
        for label, sub in [("전체", df), ("평가전(~2019-11)", df[df.index < EVAL_START])]:
            ll = leadlag(sub[col], sub["G6"])
            best_k = max(ll, key=lambda k: (abs(ll[k]) if np.isfinite(ll[k]) else -1))
            rows.append({"변수": col, "구간": label, "n": int(sub[col].notna().sum()),
                         **{f"시차{k}": round(v, 3) for k, v in ll.items()},
                         "최대|r|시차": best_k, "최대r": round(ll[best_k], 3),
                         "시차0_심리통제후": round(partial_corr(sub[col], sub["G6"], sub["V037"]), 3),
                         "심리와의상관": round(np.corrcoef(*sub[[col, "V037"]].dropna().T.values)[0, 1], 3)
                         if sub[[col, "V037"]].dropna().shape[0] >= 24 else np.nan})
    # 비교 기준: 소비심리지수 자체
    for label, sub in [("전체", df), ("평가전(~2019-11)", df[df.index < EVAL_START])]:
        ll = leadlag(sub["V037"], sub["G6"])
        rows.append({"변수": "[비교] V037 소비심리지수", "구간": label, "n": int(sub["V037"].notna().sum()),
                     **{f"시차{k}": round(v, 3) for k, v in ll.items()}})
    return pd.DataFrame(rows), df


def sido_table(sf, panel):
    df = sf.merge(panel, on=["region", "연월"], how="inner")
    rows = []
    for col in [c for c in sf.columns if c.startswith("시도검색__")]:
        # 풀링 상관(시도·월 모두 모아) 과 시도별 상관의 중위값
        pooled = {}
        for k in LEADS:
            xs = df.groupby("region")[col].shift(k)
            m = xs.notna() & df["G6"].notna()
            pooled[k] = np.corrcoef(xs[m], df["G6"][m])[0, 1] if m.sum() >= 100 else np.nan
        per = df.groupby("region").apply(lambda g: np.corrcoef(*g[[col, "G6"]].dropna().T.values)[0, 1]
                                          if g[[col, "G6"]].dropna().shape[0] >= 24 else np.nan)
        rows.append({"변수": col, "구간": "전체(풀링)", "n": int(df[col].notna().sum()),
                     **{f"시차{k}": round(v, 3) for k, v in pooled.items()},
                     "시도별r_중위": round(per.median(), 3), "시도별r_최소": round(per.min(), 3),
                     "시도별r_최대": round(per.max(), 3)})
    return pd.DataFrame(rows), df


# --------------------------------------------------------------------------- 그림
def plot_overlay(df, cols, fname, title):
    import matplotlib.pyplot as plt
    _font()
    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = pd.to_datetime(df.index + "-01")
    ax2 = ax.twinx()
    ax2.plot(x, df["G6"], color="black", lw=1.8, label="G6 6개월 뒤 월세 변화율(17시도 평균, 우축)")
    for c in cols:
        ax.plot(x, df[c], lw=1.2, alpha=0.9, label=c)
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_ylabel("검색 변환값(로그차분)")
    ax2.set_ylabel("G6 (%)")
    ax.set_title(title)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, fname), dpi=130)
    plt.close(fig)


def plot_leadlag(tab, fname, title, top=8):
    import matplotlib.pyplot as plt
    _font()
    t = tab[(tab["구간"] == "전체") & ~tab["변수"].str.startswith("[비교]")].copy()
    t = t.reindex(t["최대r"].abs().sort_values(ascending=False).index).head(top)
    base = tab[(tab["구간"] == "전체") & tab["변수"].str.startswith("[비교]")]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ks = list(LEADS)
    for _, r in t.iterrows():
        ax.plot(ks, [r[f"시차{k}"] for k in ks], marker="o", ms=3, lw=1.2, label=r["변수"])
    if len(base):
        r = base.iloc[0]
        ax.plot(ks, [r[f"시차{k}"] for k in ks], color="black", lw=2, ls="--", label=r["변수"])
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xlabel("시차 k (x_{t−k} vs G6_t)")
    ax.set_ylabel("상관계수")
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, fname), dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    wide = load_national()
    panel, nat = load_target()
    nf = build_national_features(wide)
    tab_n, dfn = national_table(nf, nat)

    print("=== 전국 개념군: G6 와의 상관 (시차 0 / 최대|r| 시차 / 심리 통제 후) ===")
    show = tab_n[tab_n["구간"] == "전체"][["변수", "n", "시차0", "최대|r|시차", "최대r", "시차0_심리통제후", "심리와의상관"]]
    print(show.to_string(index=False))

    tabs = [tab_n]
    series = [nf.add_prefix("전국__")]
    sw = load_sido()
    if sw is not None:
        sf = build_sido_features(sw, nf)
        tab_s, dfs = sido_table(sf, panel)
        print("\n=== 시도별 검색: G6 와의 풀링 상관 ===")
        print(tab_s[["변수", "n", "시차0", "시차3", "시차6", "시도별r_중위", "시도별r_최소", "시도별r_최대"]].to_string(index=False))
        tabs.append(tab_s)
        sf.to_csv(os.path.join(ANALYSIS_OUTPUT_DIR, "naver_trend_eda_series_sido.csv"), index=False, encoding="utf-8-sig")

    pd.concat(tabs, ignore_index=True).to_csv(
        os.path.join(ANALYSIS_OUTPUT_DIR, "naver_trend_eda_leadlag.csv"), index=False, encoding="utf-8-sig")
    pd.concat(series, axis=1).to_csv(
        os.path.join(ANALYSIS_OUTPUT_DIR, "naver_trend_eda_series.csv"), encoding="utf-8-sig")

    top = show.reindex(show["최대r"].abs().sort_values(ascending=False).index)["변수"].head(3).tolist()
    plot_overlay(dfn, top, "naver_trend_01_전국_겹쳐보기.png", "네이버 검색 변환값(상위 3개)과 6개월 뒤 월세 변화율")
    plot_leadlag(tab_n, "naver_trend_02_전국_시차상관.png", "시차별 상관: 검색 변수 vs G6 (점선 = 소비심리지수)")
    print(f"\n출력: {ANALYSIS_OUTPUT_DIR}/naver_trend_eda_*.csv, {FIG_DIR}/naver_trend_*.png")


if __name__ == "__main__":
    main()
