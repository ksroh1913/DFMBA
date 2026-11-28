# -*- coding: utf-8 -*-
"""
학습 창 비교: 확장 창(기준) 대 N년 롤링 창 — 6개월 월세 변화율 회귀

먼저 run_regression.py 로 창마다 결과를 만든다 (모두 --by-driver).
  확장 창    : ml_박준우/output/reg_driver
  N년 롤링   : ml_박준우/output/reg_window/rolling_<N>y   (python ml_박준우/exp/run_regression.py --by-driver --window N --out ...)

  python ml_박준우/exp/compare_windows.py

출력 (ml_박준우/output/reg_window/)
  창비교_요약.csv    창 x 패널 x 묶음 x 모형: RMSE, 확장 창 대비 비율, 나은 연도, DM 검정(확장 창 대비), 같은 창 M1 대비 비율
  창비교_연도별.csv  연도별 RMSE
  R05_창별RMSE.png   묶음별 RMSE를 창마다 나란히
  R06_창별연도RMSE.png  연도별 RMSE 추이 (M1, M1+M2)
"""
import glob
import os
import re
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_regression as RG  # noqa: E402

OUTPUT = os.path.dirname(RG.OUT)
EXPANDING = "확장"
SHOW_SETS = [RG.BASE_SET, RG.FULL_SET]   # 그림에 늘 넣는 묶음 + 동인별 묶음은 이름에 ② ④ 가 든 것


def load():
    folders = {EXPANDING: os.path.join(OUTPUT, "reg_driver")}
    for f in sorted(glob.glob(os.path.join(OUTPUT, "reg_window", "rolling_*y"))):
        folders[f"롤링 {re.search(r'rolling_(\d+)y', f).group(1)}년"] = f
    preds = {}
    for name, f in folders.items():
        path = os.path.join(f, "예측값.csv")
        if not os.path.exists(path):
            raise SystemExit(f"{path} 가 없습니다. run_regression.py 를 먼저 돌리세요.")
        preds[name] = pd.read_csv(path)
    return preds


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def summarize(preds):
    keys = ["패널", "묶음", "모형", "region", "month"]
    base = preds[EXPANDING].set_index(keys)
    rows, yearly = [], []
    for win, P in preds.items():
        P = P[P["묶음"] != "-"]
        for (panel, s, m), g in P.groupby(["패널", "묶음", "모형"], sort=False):
            e = (g["예측"] - g["실제"]).values
            yr = g.assign(e=e).groupby("시험연도")["e"].apply(rmse)
            for y, v in yr.items():
                yearly.append({"창": win, "패널": panel, "묶음": s, "모형": m, "시험연도": y, "RMSE": v})
            m1 = P[(P["패널"] == panel) & (P["묶음"] == RG.BASE_SET) & (P["모형"] == m)]
            rec = {"창": win, "패널": panel, "묶음": s, "모형": m, "RMSE": rmse(e),
                   "같은창_M1대비": rmse(e) / rmse(m1["예측"] - m1["실제"])}
            if win != EXPANDING:
                b = base.loc[[(panel, s, m, r, t) for r, t in zip(g.region, g.month)]]
                eb = (b["예측"] - b["실제"]).values
                ry = pd.Series(eb).groupby(g["시험연도"].values).apply(rmse)
                rec["확장창대비"] = rmse(e) / rmse(eb)
                rec["확장창보다_나은연도"] = f"{int((yr.values < ry.values).sum())}/{len(yr)}"
                rec["DM_t"], rec["DM_p"] = RG.dm_test(eb, e, g["month"].values)
            rows.append(rec)
    return pd.DataFrame(rows), pd.DataFrame(yearly)


WIN_COLORS = ["#2b3a4a", "#7fa7d6", "#1f5fae", "#0d3a73", "#5a8f3d"]


def plot_sets(summ, path):
    wins = list(summ["창"].unique())
    sets = [s for s in summ["묶음"].unique() if s in SHOW_SETS or any(k in s for k in ("②", "④"))]
    panels, models = list(summ["패널"].unique()), list(RG.models())
    fig, axes = plt.subplots(len(panels), len(models), figsize=(13, 3.9 * len(panels)), squeeze=False)
    w = 0.8 / len(wins)
    for i, panel in enumerate(panels):
        for j, m in enumerate(models):
            a = axes[i][j]
            for k, win in enumerate(wins):
                s = summ[(summ["창"] == win) & (summ["패널"] == panel) & (summ["모형"] == m)].set_index("묶음").loc[sets]
                x = np.arange(len(sets)) + (k - (len(wins) - 1) / 2) * w
                a.bar(x, s["RMSE"], width=w * 0.95, color=WIN_COLORS[k % len(WIN_COLORS)], label=win)
                for xx, v in zip(x, s["RMSE"]):
                    a.text(xx, v, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color=RG.MUTED, rotation=90)
            a.set_xticks(np.arange(len(sets)))
            a.set_xticklabels([s.replace("M1+", "+").replace(" ", "\n", 1) for s in sets], fontsize=8)
            a.set_title(f"{panel} · {m}", loc="left", fontsize=11)
            a.set_ylabel("RMSE (%p)")
            lo = summ[(summ["패널"] == panel) & (summ["모형"] == m) & summ["묶음"].isin(sets)]["RMSE"]
            a.set_ylim(max(0, lo.min() - 0.35), lo.max() + 0.25)
            if i == 0 and j == 0:
                a.legend(frameon=False, fontsize=8.5, ncol=len(wins))
    fig.suptitle("학습 창 길이별 예측 오차(RMSE, 2021~2025) — 낮을수록 정확", x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_years(yearly, path):
    wins = list(yearly["창"].unique())
    panels, models = list(yearly["패널"].unique()), list(RG.models())
    fig, axes = plt.subplots(len(panels), len(models) * 2, figsize=(16, 3.4 * len(panels)), squeeze=False)
    for i, panel in enumerate(panels):
        for j, (m, s) in enumerate([(m, s) for m in models for s in SHOW_SETS]):
            a = axes[i][j]
            for k, win in enumerate(wins):
                y = yearly[(yearly["창"] == win) & (yearly["패널"] == panel) & (yearly["모형"] == m) & (yearly["묶음"] == s)]
                a.plot(y["시험연도"], y["RMSE"], marker="o", ms=3.5, lw=1.6 if win == EXPANDING else 1.2,
                       color=WIN_COLORS[k % len(WIN_COLORS)], label=win, ls="-" if win == EXPANDING else "--")
            a.set_title(f"{panel} · {m} · {s}", loc="left", fontsize=10)
            a.set_xticks(sorted(yearly["시험연도"].unique()))
            if i == 0 and j == 0:
                a.legend(frameon=False, fontsize=8)
            if j == 0:
                a.set_ylabel("RMSE (%p)")
    fig.suptitle("시험연도별 RMSE: 확장 창 대 롤링 창", x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    out = os.path.join(OUTPUT, "reg_window")
    os.makedirs(out, exist_ok=True)
    summ, yearly = summarize(load())
    summ.to_csv(os.path.join(out, "창비교_요약.csv"), index=False, encoding="utf-8-sig")
    yearly.to_csv(os.path.join(out, "창비교_연도별.csv"), index=False, encoding="utf-8-sig")
    RG.style()
    plot_sets(summ, os.path.join(out, "R05_창별RMSE.png"))
    plot_years(yearly, os.path.join(out, "R06_창별연도RMSE.png"))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
