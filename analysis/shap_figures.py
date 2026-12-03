# -*- coding: utf-8 -*-
"""
SHAP 결과 그림 — shap_eval.py 출력 폴더를 읽어 PNG 2장을 만든다(발표 자료용 정적 그림).
  SHAP_상위15.png : 과제 4개(6개월 변화율 E2·트리 평균 E1 / 급등 확률 E1 / 급락 확률 E1)별 평균 |SHAP| 상위 15개 특성, 전체 대비 비중(%)
  SHAP_동인별.png : 같은 값을 동인(결정 로그 ①~⑥ + 자기 추세·지역·실거래·정책)으로 합친 비중(%)
실행  python analysis/shap_figures.py <SHAP 폴더> "<그림 제목>"
"""
import os, sys, re
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

for p in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "C:/Windows/Fonts/malgun.ttf"):
    if os.path.exists(p):
        fm.fontManager.addfont(p); plt.rcParams["font.family"] = fm.FontProperties(fname=p).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
INK, INK2, GRID, BAR = "#191919", "#666666", "#e6e6e6", "#257de0"
TASKS = [("reg", "6개월 변화율 — 최종 E2"), ("reg_tree", "6개월 변화율 — 트리 평균 E1"), ("up", "급등 확률 (E1)"), ("dn", "급락 확률 (E1)")]
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "전처리결정로그_10차.csv")


SHORT = {"V061": "주택가격전망CSI(권역)", "V072": "주택보급률", "V036": "아파트 매매거래량", "V035": "아파트 전체 거래량", "V071": "정책대출 잔액",
         "V069": "가계대출 잔액", "V007": "매매 실거래 건수", "V006": "월세 비중(실거래)", "V060": "대출태도지수", "V066": "임금총액",
         "V074": "가구 소득", "V050": "지역 주택관련대출", "V056": "주담대 금리", "V057": "전세대출 금리", "V059": "비은행 주담대 금리",
         "V077": "임대주택 공급", "V024": "서울 주거용 신축허가", "V078": "LTV·DSTI 규제 변경", "V064": "KOSPI", "V046": "M2 통화량",
         "V044": "CD 91일 금리", "V045": "국고채 3년 금리", "V043": "기준금리", "V067": "선행지수 순환변동치", "V070": "수출액"}


def label(f, names):
    if f in ("past1", "past3", "past6"):
        return f"타깃 과거 {f[4:]}개월 변화"
    if f.startswith("RTMS_past"):
        return f"실거래 지수 {f[9:]}개월 변화(t−1)"
    if f.startswith("R_"):
        return f"지역: {f[2:]}"
    k = f.split("_")[0]
    if k in ("V090", "V091", "V092", "V093"):
        return f"{k} 정책기조_" + f.split("_")[2].replace("기조", "") + " 12개월"
    nm = SHORT.get(k) or names.get(k, f.split("_")[1] if "_" in f else f)
    nm = re.sub(r"\s+", " ", str(nm))
    return f"{k} {nm[:16]}"


def panel(ax, s, title, unit="%"):
    s = s.iloc[::-1]
    y = np.arange(len(s))
    ax.barh(y, s.values, height=0.6, color=BAR, edgecolor="none")
    for i, v in enumerate(s.values):
        ax.text(v + s.max() * 0.015, i, f"{v:.1f}", va="center", ha="left", fontsize=8, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels(s.index, fontsize=8.5, color=INK)
    ax.set_title(title, fontsize=11, color=INK, loc="left", pad=8)
    ax.set_xlim(0, s.max() * 1.18)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=INK2, labelsize=8); ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"평균 |SHAP| 비중({unit})", fontsize=8.5, color=INK2)


def main():
    d, title = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ""
    lg = pd.read_csv(LOG, encoding="utf-8-sig") if os.path.exists(LOG) else pd.DataFrame(columns=["ID", "변수명"])
    names = dict(zip(lg["ID"], lg["변수명"]))
    R = pd.read_csv(os.path.join(d, "중요도_순위.csv"), encoding="utf-8-sig")
    G = pd.read_csv(os.path.join(d, "동인별_중요도.csv"), encoding="utf-8-sig")
    tasks = [(k, t) for k, t in TASKS if k in set(R["과제"])]
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.9 * len(tasks), 6.2))
    axes = np.atleast_1d(axes)
    for ax, (k, t) in zip(axes, tasks):
        r = R[R["과제"] == k].head(15)
        panel(ax, pd.Series(r["비중%"].values, index=[label(f, names) for f in r["특성"]]), t)
    fig.suptitle(title + " — 평균 |SHAP| 상위 15 (평가기간 매달 표본 밖 설명)", fontsize=12.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(d, "SHAP_상위15.png"), dpi=200, facecolor="white"); plt.close(fig)
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.9 * len(tasks), 4.2))
    axes = np.atleast_1d(axes)
    for ax, (k, t) in zip(axes, tasks):
        g = G[G["과제"] == k]
        panel(ax, pd.Series(g["비중%"].values, index=g["동인"].values), t)
    fig.suptitle(title + " — 동인별 평균 |SHAP| 비중", fontsize=12.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(os.path.join(d, "SHAP_동인별.png"), dpi=200, facecolor="white"); plt.close(fig)
    print("그림:", os.path.join(d, "SHAP_상위15.png"), os.path.join(d, "SHAP_동인별.png"))


if __name__ == "__main__":
    main()
