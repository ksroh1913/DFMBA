# -*- coding: utf-8 -*-
"""
[회귀 비교] 월세통합가격지수의 향후 6개월 변화율 예측 — 기준 M1(가격 관성) 대 구조요인 추가

목표: g(t) = 100 x (R(t+5)/R(t-1) - 1). ml/run_baseline.py 의 engineer() 가 만드는 g 그대로
       (t월 말에 공표된 마지막 월세지수 R(t-1)에서 6개월 뒤까지의 누적 변화율, %)
변수: ml/run_baseline.py 와 같은 2차 시트·가공·결측 필터 (run_experiments.build 를 그대로 쓴다)
검증: 같은 시간순 확장 창. 시험연도 2021~2025, 학습 = 결정월 <= (Y-1)년 7월. 지역 더미(고정효과) 포함
모형: 기준 분류 모형을 회귀로 옮긴 것
        선형 = 결측 중앙값 대체 + 표준화 + Ridge(alpha=10)  (기준 로짓의 L2, C=0.1 에 대응)
        ET   = 결측 중앙값 대체 + ExtraTreesRegressor (기준과 같은 400그루, 잎 최소 20, max_features=sqrt)
참고: 변화없음(예측 0), 관성 그대로(예측 = 직전 6개월 변화율)

변수 묶음
  M1(기준) : 가격 관성 4개
  M1+M2    : 가격 관성 + 구조요인 전체
  --by-driver 를 주면 M1+① … M1+⑥ (구조요인을 동인별로 하나씩 더한 묶음)도 돈다

  python ml_박준우/exp/run_regression.py
  python ml_박준우/exp/run_regression.py --by-driver
  python ml_박준우/exp/run_regression.py --window 4     # 학습을 최근 4년(48개월)으로 굴리는 롤링 창

출력 (ml_박준우/output/reg/)
  성과_요약.csv     묶음 x 모형별 RMSE·MAE·방향일치율, 같은 모형 M1 대비 비율, 나은 연도, DM 검정
  성과_연도별.csv   연도별 RMSE
  오차범위.csv      |오차| 50·80·90% 분위: '실제 변화율이 예측 ± 이 값 안에 들어온 비율'
  R01~R03_*.png     연도별 RMSE, 오차 분포, 실제 대 예측 추이
  예측값.csv        행별 실제·예측 (git 제외)
"""
import argparse
import os
import sys
import warnings

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_experiments as R  # noqa: E402

rb = R.rb
OUT = os.path.join(os.path.dirname(R.OUT), "reg")
BASE_SET = "M1(기준)"
FULL_SET = "M1+M2"
MOM6 = "M1_월세_6개월변화"
INK, MUTED, GRID = "#1d2733", "#6b7785", "#e4e8ec"
COLORS = {BASE_SET: "#9aa5b1", FULL_SET: "#1f5fae"}

warnings.filterwarnings("ignore")


def models():
    return {
        "선형": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0)),
        "ET": lambda: make_pipeline(SimpleImputer(strategy="median"),
                                    ExtraTreesRegressor(n_estimators=400, min_samples_leaf=20, max_features="sqrt",
                                                        n_jobs=4, random_state=0)),
    }


def make_sets(m1, m2, by_driver):
    sets = {BASE_SET: m1, FULL_SET: m1 + m2}
    if by_driver:
        groups = {}
        for c in m2:
            groups.setdefault(rb.driver_of(c), []).append(c)
        for drv in sorted(groups):
            sets[f"M1+{drv}"] = m1 + groups[drv]
    return sets


def train_start(cutoff, window):
    """롤링 창의 첫 결정월. window 년이면 cutoff 를 포함해 window x 12 개월. 0 이면 확장 창(처음부터)."""
    if not window:
        return 0
    y, m = divmod(cutoff, 100)
    k = y * 12 + (m - 1) - (window * 12 - 1)
    return (k // 12) * 100 + k % 12 + 1


def run_panel(name, sheet, ycol, xlsx, by_driver, window=0):
    d, m1, m2, _ = R.build({}, R.read_sheet(xlsx, sheet), ycol)
    regions = pd.get_dummies(d["region"], prefix="지역").astype(float)
    sets = make_sets(m1, m2, by_driver)
    recs = []
    for yr in rb.TEST_YEARS:
        cutoff = (yr - 1) * 100 + 7
        tr = d[(d.month <= cutoff) & (d.month >= train_start(cutoff, window))]
        te = d[(d.month >= yr * 100 + 1) & (d.month <= yr * 100 + 12)]
        if te.empty:
            continue
        base = {"패널": name, "시험연도": yr, "region": te.region.values, "month": te.month.values, "실제": te.g.values}
        for setname, cols in sets.items():
            Xtr = pd.concat([tr[cols], regions.loc[tr.index]], axis=1).values
            Xte = pd.concat([te[cols], regions.loc[te.index]], axis=1).values
            for mname, mk in models().items():
                pred = mk().fit(Xtr, tr.g.values).predict(Xte)
                recs.append(pd.DataFrame({**base, "묶음": setname, "모형": mname, "예측": pred}))
        recs.append(pd.DataFrame({**base, "묶음": "-", "모형": "참고: 변화없음", "예측": 0.0}))
        recs.append(pd.DataFrame({**base, "묶음": "-", "모형": "참고: 관성 그대로", "예측": te[MOM6].values}))
    counts = {k: len(v) for k, v in sets.items()}
    return pd.concat(recs, ignore_index=True), counts


def dm_test(e_ref, e_new, months):
    """Diebold-Mariano: 월별로 지역 평균한 제곱오차 차이, 6개월 목표가 겹치므로 Newey-West 5시차. 양수 = 새 모형이 정확."""
    dl = pd.Series(e_ref ** 2 - e_new ** 2).groupby(months).mean().sort_index().values
    n = len(dl)
    if n < 10:
        return np.nan, np.nan
    u = dl - dl.mean()
    lr = u @ u / n
    for k in range(1, 6):
        lr += 2 * (1 - k / 6) * (u[k:] @ u[:-k]) / n
    t = dl.mean() / np.sqrt(lr / n)
    return t, 2 * (1 - stats.norm.cdf(abs(t)))


def score(P):
    P = P.assign(오차=P["예측"] - P["실제"])
    rows, yearly, bands = [], [], []
    for (panel, s, m), g in P.groupby(["패널", "묶음", "모형"], sort=False):
        e = g["오차"].values
        ref = P[(P["패널"] == panel) & (P["묶음"] == BASE_SET) & (P["모형"] == m)]
        rec = {"패널": panel, "묶음": s, "모형": m, "시험행수": len(g),
               "RMSE": np.sqrt(np.mean(e ** 2)), "MAE": np.mean(np.abs(e)),
               "방향일치율": np.mean(np.sign(g["예측"]) == np.sign(g["실제"])),
               "평균오차(편향)": np.mean(e)}
        yr = g.groupby("시험연도")["오차"].apply(lambda x: np.sqrt(np.mean(x ** 2)))
        for y, v in yr.items():
            yearly.append({"패널": panel, "묶음": s, "모형": m, "시험연도": y, "RMSE": v})
        if s != BASE_SET and not ref.empty:
            ref = ref.set_index(["region", "month"]).loc[list(zip(g.region, g.month))]
            er = ref["예측"].values - ref["실제"].values
            rec["M1대비_RMSE비율"] = rec["RMSE"] / np.sqrt(np.mean(er ** 2))
            ry = pd.Series(er).groupby(g["시험연도"].values).apply(lambda x: np.sqrt(np.mean(x ** 2)))
            rec["M1보다_나은연도"] = f"{int((yr.values < ry.values).sum())}/{len(yr)}"
            rec["DM_t"], rec["DM_p"] = dm_test(er, e, g["month"].values)
        rows.append(rec)
        a = np.abs(e)
        bands.append({"패널": panel, "묶음": s, "모형": m, "|오차|_50%": np.quantile(a, 0.5),
                      "|오차|_80%": np.quantile(a, 0.8), "|오차|_90%": np.quantile(a, 0.9),
                      "오차_10%분위": np.quantile(e, 0.1), "오차_90%분위": np.quantile(e, 0.9),
                      "실제변화율_표준편차": g["실제"].std(), "실제변화율_|평균|": g["실제"].abs().mean()})
    return pd.DataFrame(rows), pd.DataFrame(yearly), pd.DataFrame(bands)


# ── 그림 ──

def style():
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})


def best_model(summ, panel):
    s = summ[(summ["패널"] == panel) & (summ["묶음"] == FULL_SET)]
    return s.loc[s["RMSE"].idxmin(), "모형"]


def plot_yearly(yearly, summ, panels, path):
    fig, axes = plt.subplots(len(panels), 2, figsize=(12, 3.6 * len(panels)), squeeze=False)
    for i, panel in enumerate(panels):
        for j, m in enumerate(models()):
            a = axes[i][j]
            for k, s in enumerate((BASE_SET, FULL_SET)):
                y = yearly[(yearly["패널"] == panel) & (yearly["묶음"] == s) & (yearly["모형"] == m)]
                a.bar(y["시험연도"] + (k - 0.5) * 0.38, y["RMSE"], width=0.36, color=COLORS[s], label=s)
                for _, r in y.iterrows():
                    a.text(r["시험연도"] + (k - 0.5) * 0.38, r["RMSE"], f"{r['RMSE']:.2f}", ha="center", va="bottom",
                           fontsize=8, color=MUTED)
            ss = summ[(summ["패널"] == panel) & (summ["모형"] == m)].set_index("묶음")
            a.set_title(f"{panel} · {m}   전체 RMSE {ss.loc[BASE_SET, 'RMSE']:.2f} → {ss.loc[FULL_SET, 'RMSE']:.2f}%p",
                        loc="left", fontsize=11)
            a.set_ylabel("RMSE (%p)")
            a.set_xticks(sorted(yearly["시험연도"].unique()))
            if i == 0 and j == 0:
                a.legend(frameon=False, fontsize=9)
    fig.suptitle("시험연도별 예측 오차(RMSE): 가격 관성만 vs 구조요인 추가", x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_errors(P, summ, bands, panels, path):
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.2), squeeze=False)
    for i, panel in enumerate(panels):
        a = axes[0][i]
        m = best_model(summ, panel)
        lim = 0
        for s in (BASE_SET, FULL_SET):
            g = P[(P["패널"] == panel) & (P["묶음"] == s) & (P["모형"] == m)]
            e = g["예측"] - g["실제"]
            lim = max(lim, np.quantile(np.abs(e), 0.99))
            a.hist(e, bins=50, alpha=0.55 if s == BASE_SET else 0.75, color=COLORS[s], label=s, density=True)
        b = bands[(bands["패널"] == panel) & (bands["묶음"] == FULL_SET) & (bands["모형"] == m)].iloc[0]
        for q, ls in (("|오차|_80%", "--"), ("|오차|_90%", ":")):
            for sign in (-1, 1):
                a.axvline(sign * b[q], color=INK, lw=1, ls=ls)
            a.text(b[q], a.get_ylim()[1] * (0.92 if ls == "--" else 0.8), f" {q[-3:]}: ±{b[q]:.2f}%p", fontsize=8.5,
                   color=INK)
        a.set_xlim(-lim, lim)
        a.set_title(f"{panel} · {m}  (예측 - 실제, %p)", loc="left", fontsize=11)
        a.set_yticks([])
        a.legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("6개월 변화율 예측 오차 분포 — 점선 안에 실제값의 80%(--)·90%(··)가 들어온다", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_paths(P, summ, bands, panels, path):
    targets = []
    for panel in panels:
        regs = set(P.loc[P["패널"] == panel, "region"])
        pick = next((r for r in ("서울", "강남구") if r in regs), None)
        if pick:
            targets.append((panel, pick, f"{panel}: {pick}"))
        targets.append((panel, None, f"{panel}: 지역 평균"))
    fig, axes = plt.subplots(len(targets), 1, figsize=(12, 2.9 * len(targets)), squeeze=False)
    for ax, (panel, region, title) in zip(axes[:, 0], targets):
        m = best_model(summ, panel)
        q80 = bands[(bands["패널"] == panel) & (bands["묶음"] == FULL_SET) & (bands["모형"] == m)]["|오차|_80%"].iloc[0]
        lines = {}
        for s in (BASE_SET, FULL_SET):
            g = P[(P["패널"] == panel) & (P["묶음"] == s) & (P["모형"] == m)]
            if region:
                g = g[g["region"] == region]
            lines[s] = g.groupby("month")[["실제", "예측"]].mean()
        x = pd.to_datetime(lines[FULL_SET].index.astype(str), format="%Y%m")
        full = lines[FULL_SET]
        ax.fill_between(x, full["예측"] - q80, full["예측"] + q80, color=COLORS[FULL_SET], alpha=0.12,
                        label=f"{FULL_SET} 예측 ±{q80:.2f}%p (80% 범위)")
        ax.plot(x, full["실제"], color=INK, lw=2, label="실제 6개월 변화율")
        ax.plot(x, lines[BASE_SET]["예측"].values, color=COLORS[BASE_SET], lw=1.4, ls="--", label=f"{BASE_SET} 예측")
        ax.plot(x, full["예측"], color=COLORS[FULL_SET], lw=1.6, label=f"{FULL_SET} 예측")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(f"{title} · {m}", loc="left", fontsize=11)
        ax.set_ylabel("%")
    axes[0][0].legend(frameon=False, fontsize=8.5, ncol=4, loc="upper left")
    fig.suptitle("결정월 기준 향후 6개월 월세 변화율: 실제와 예측 (시험 구간 2021~2025)", x=0.01, ha="left", fontsize=14,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_drivers(summ, panels, path):
    """동인별로 하나씩 더했을 때 M1 대비 RMSE 비율. 1 보다 작으면 나아짐, 진한 색은 DM 검정 p < 0.05."""
    sets = [s for s in summ["묶음"].unique() if s.startswith("M1+")]
    fig, axes = plt.subplots(len(panels), 2, figsize=(12, 0.42 * len(sets) * len(panels) + 1.6), squeeze=False)
    for i, panel in enumerate(panels):
        for j, m in enumerate(models()):
            a = axes[i][j]
            s = summ[(summ["패널"] == panel) & (summ["모형"] == m)].set_index("묶음").loc[sets]
            ratio = s["M1대비_RMSE비율"].values
            sig = s["DM_p"].values < 0.05
            colors = [("#1f5fae" if r < 1 else "#c0533a") if g else ("#9cbbe3" if r < 1 else "#e7b2a5")
                      for r, g in zip(ratio, sig)]
            y = np.arange(len(sets))[::-1]
            a.barh(y, ratio - 1, left=1, color=colors, height=0.62)
            a.axvline(1, color=INK, lw=1)
            for yy, r, yrs in zip(y, ratio, s["M1보다_나은연도"].values):
                a.text(r + (0.01 if r >= 1 else -0.01), yy, f"{r:.2f}  ({yrs})", va="center",
                       ha="left" if r >= 1 else "right", fontsize=8.5, color=INK)
            a.set_yticks(y)
            a.set_yticklabels([x.replace("M1+", "+ ") for x in sets], fontsize=9)
            lo, hi = min(ratio.min(), 0.85), max(ratio.max(), 1.15)
            a.set_xlim(lo - 0.12, hi + 0.12)
            a.set_title(f"{panel} · {m}  (M1 RMSE {s['RMSE'].iloc[0] / ratio[0]:.2f}%p)", loc="left", fontsize=11)
            a.grid(axis="y", visible=False)
    fig.suptitle("가격 관성(M1)에 동인을 하나씩 더했을 때의 RMSE 비율 — 1보다 작으면 개선, 진한 색은 DM p<0.05, (M1보다 나은 연도)",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", help="전처리 엑셀 (기본: 가장 최근 데이터취합_전처리_*.xlsx)")
    ap.add_argument("--by-driver", action="store_true", help="구조요인을 동인별로 하나씩 더한 묶음도 돌린다")
    ap.add_argument("--window", type=int, default=0, help="학습 창 길이(년). 0 이면 확장 창(기본, 기준 모형과 같음)")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    xlsx = os.path.join(R.BASE, args.xlsx) if args.xlsx and not os.path.isabs(args.xlsx) else (args.xlsx or rb.latest_xlsx())
    os.makedirs(args.out, exist_ok=True)
    print(f"입력: {os.path.basename(xlsx)} → {args.out} · 학습 창: {f'{args.window}년 롤링' if args.window else '확장'}")
    allp = []
    for name, (sheet, ycol) in rb.PANELS.items():
        p, counts = run_panel(name, sheet, ycol, xlsx, args.by_driver, args.window)
        allp.append(p)
        print(f"  {name}: " + ", ".join(f"{k} {v}개" for k, v in counts.items()))
    P = pd.concat(allp, ignore_index=True)
    P.to_csv(os.path.join(args.out, "예측값.csv"), index=False, encoding="utf-8-sig")
    summ, yearly, bands = score(P)
    summ.to_csv(os.path.join(args.out, "성과_요약.csv"), index=False, encoding="utf-8-sig")
    yearly.to_csv(os.path.join(args.out, "성과_연도별.csv"), index=False, encoding="utf-8-sig")
    bands.to_csv(os.path.join(args.out, "오차범위.csv"), index=False, encoding="utf-8-sig")
    panels = list(rb.PANELS)
    style()
    plot_yearly(yearly, summ, panels, os.path.join(args.out, "R01_연도별RMSE.png"))
    plot_errors(P, summ, bands, panels, os.path.join(args.out, "R02_오차분포.png"))
    plot_paths(P, summ, bands, panels, os.path.join(args.out, "R03_실제vs예측.png"))
    if args.by_driver:
        plot_drivers(summ, panels, os.path.join(args.out, "R04_동인별비교.png"))
    pd.set_option("display.width", 250)
    print(summ.round(3).to_string(index=False))
    print(bands.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
