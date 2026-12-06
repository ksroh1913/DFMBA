"""F_v6 5단계: 분석 보고서 HTML (5쪽 + 부록) → out/F_v6_시도와_원인분석.html
읽는 것: out/03_long.csv(03_tables), out/04_변수진단.csv(04_diagnose), F_v3 out(실거래 Y 분석), 입력표(정책 시계열)
그림은 matplotlib PNG를 HTML 안에 넣음(파일 하나로 열림).
"""
import base64
import io
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
M = os.path.dirname(EXP)  # 3_experiments
F3 = os.path.join(M, "data", "from_F_v3_v4", "F_v3_index_analysis")
OUT = os.path.join(EXP, "analysis", "output")
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})
NAVY, ORANGE, TEAL, GRAY, RED, GREEN = "#1F2A44", "#D9692B", "#2A9D8F", "#9AA5B8", "#C0392B", "#2E8B57"

L = pd.read_csv(os.path.join(EXP, "out", "03_long.csv"), encoding="utf-8-sig")
DG = pd.read_csv(os.path.join(EXP, "out", "04_변수진단.csv"), encoding="utf-8-sig")
ALL = L[L.기간 == "전체 21.01~26.03"]
NAMES = list(dict.fromkeys(L.실험))
BASE = [n for n in NAMES if n.startswith("S00")][0]
SIG = {"MAE": 0.004, "PR-AUC": 0.0072, "F1": 0.0118}   # 난수 4번 재실행 표준편차 (F_v4 11_overfit_score)


def v(exp, task, model, met, period="전체 21.01~26.03"):
    q = L[(L.실험 == exp) & (L.과제 == task) & (L.모형 == model) & (L.지표 == met) & (L.기간 == period)]["값"]
    return float(q.iloc[0]) if len(q) else np.nan


def img(fig):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}">'


KEYS = [("변화율", "E2 트리+추세", "MAE", "변화율 MAE (E2)"), ("변화율", "E3 적응가중", "MAE", "변화율 MAE (E3)"), ("변화율", "ET", "MAE", "변화율 MAE (ET)"),
        ("급등", "E1 트리평균", "PR-AUC", "급등 PR-AUC (E1)"), ("급등", "RF", "PR-AUC", "급등 PR-AUC (RF)"), ("급등", "E1 트리평균", "F1", "급등 F1 (E1)"),
        ("급락", "XGB", "PR-AUC", "급락 PR-AUC (XGB)"), ("급락", "E1 트리평균", "PR-AUC", "급락 PR-AUC (E1)"),
        ("급락", "XGB", "F1", "급락 F1 (XGB)"), ("급락", "E1 트리평균", "F1", "급락 F1 (E1)"), ("급락", "E1 트리평균", "BSS", "급락 BSS (E1)")]


def cell(x, base=None, lower=False, sig=None, fmt="{:.3f}"):
    if pd.isna(x):
        return "<td class='na'>–</td>"
    if base is None or pd.isna(base):
        return f"<td>{fmt.format(x)}</td>"
    d = x - base
    good = (d < 0) if lower else (d > 0)
    s = sig or 0
    cls = "eq" if abs(d) <= 2 * s else ("up" if good else "dn")
    return f"<td class='{cls}'>{fmt.format(x)}<span class='d'>{d:+.3f}</span></td>"


def key_table(exps, keys=KEYS, note=""):
    h = "<table class='t'><tr><th>실험</th>" + "".join(f"<th>{k[3]}</th>" for k in keys) + "</tr>"
    for e in exps:
        h += f"<tr class='{'base' if e == BASE else ''}'><td class='n'>{e}</td>"
        for task, mo, met, _ in keys:
            x = v(e, task, mo, met)
            b = None if e == BASE else v(BASE, task, mo, met)
            h += cell(x, b, lower=met in ("MAE", "RMSE", "Brier"), sig=SIG.get(met, 0.01))
        h += "</tr>"
    return h + f"</table><p class='cap'>작은 숫자 = 기준(노란 줄) 대비 차이. 초록 = 좋아짐, 빨강 = 나빠짐, 회색 = 유의미한 차이 없음(난수 재실행 ±2σ 안). {note}</p>"


def full_table(exps, task):
    q = ALL[(ALL.과제 == task) & ALL.실험.isin(exps)]
    mods = [m for m in dict.fromkeys(q.모형) if m != "(사건)"]
    mets = [m for m in dict.fromkeys(q.지표) if m not in ("사건 수", "사건 비율")]
    lab = {"변화율": "변화율 (6개월 변화율 예측)", "급등": "급등 경보 (6개월 +1% 이상, Y=실거래는 +3.3%)", "급락": "급락 경보 (6개월 −1% 이하, Y=실거래는 −3.3%)"}[task]
    h = f"<h4 class='tl'>▸ {lab}</h4><div class='scroll'><table class='t full'><tr><th rowspan=2>실험</th>" + "".join(f"<th colspan={len(mets)} class='g'>{m}</th>" for m in mods) + "</tr><tr>"
    h += "".join(f"<th class='s'>{k}{' ↓' if k in ('MAE', 'RMSE', 'Brier') else ''}</th>" for _ in mods for k in mets) + "</tr>"
    for e in exps:
        h += f"<tr class='{'base' if e == BASE else ''}'><td class='n'>{e}</td>"
        for m in mods:
            for k in mets:
                x = v(e, task, m, k)
                b = None if (e == BASE or e.startswith("Y")) else v(BASE, task, m, k)
                h += cell(x, b, lower=k in ("MAE", "RMSE", "Brier"), sig=SIG.get(k, 0.01)).replace("<span class='d'>", "<span class='d s'>")
        h += "</tr>"
    return h + "</table></div>"


# ---------------- 1쪽: 한눈에 ----------------
def code(e):
    return e.split(" ")[0]


MAIN = ("S00", "S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S09", "S10", "S11", "S12", "S13", "S14", "S15", "S16", "S17")
S = sorted([n for n in NAMES if code(n) in MAIN], key=lambda n: MAIN.index(code(n)))
FIG_S = [n for n in S if code(n) not in ("S16", "S17")]   # 모멘텀만은 차이가 너무 커서 그림에서 뺌(표에는 있음)
_AO = ("S00", "S13", "S10", "S14", "S12", "S15", "S16", "S17")
ADJ = sorted([n for n in NAMES if code(n) in _AO], key=lambda n: _AO.index(code(n)))
fig, axes = plt.subplots(1, 4, figsize=(15, 6.4), sharey=True)
show = [(("변화율", "E2 트리+추세", "MAE"), "변화율 MAE (E2)\n← 좋아짐", True), (("급등", "E1 트리평균", "PR-AUC"), "급등 PR-AUC (E1)\n좋아짐 →", False),
        (("급락", "XGB", "PR-AUC"), "급락 PR-AUC (XGB)\n좋아짐 →", False), (("급락", "XGB", "F1"), "급락 F1 (XGB)\n좋아짐 →", False)]
ys = np.arange(len(FIG_S) - 1)[::-1]
for ax, ((task, mo, met), title, low) in zip(axes, show):
    b = v(BASE, task, mo, met)
    d = np.array([v(e, task, mo, met) - b for e in FIG_S[1:]])
    good = (d < 0) if low else (d > 0)
    sg = 2 * SIG.get(met, 0.01)
    col = [GRAY if abs(x) <= sg else (GREEN if g else RED) for x, g in zip(d, good)]
    ax.axvspan(-sg, sg, color="#EEEEEE")
    ax.barh(ys, d, color=col)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(title, fontsize=11)
for ax in axes[:1]:
    ax.set_yticks(ys)
    ax.set_yticklabels([(e.split(" (")[0] if len(e) > 34 else e).replace("−", "-") for e in FIG_S[1:]], fontsize=9.5)
fig.suptitle("중간발표 기준 대비 차이 (회색 띠 = 유의미하지 않은 범위: 난수만 바꿔 다시 돌렸을 때의 ±2σ)", x=0.01, y=1.07, ha="left", fontsize=12.5)
P1_FIG = img(fig)


def verdict(e, base=None):
    base = base or BASE
    out = []
    for task, mo, met, lab, low in (("변화율", "E2 트리+추세", "MAE", "변화율 오차", True), ("급등", "E1 트리평균", "PR-AUC", "급등 PR-AUC", False),
                                    ("급락", "XGB", "PR-AUC", "급락 PR-AUC", False), ("급락", "XGB", "F1", "급락 F1", False)):
        d = v(e, task, mo, met) - v(base, task, mo, met)
        sg = 2 * SIG.get(met, 0.01)
        if abs(d) > sg:
            out.append(("+" if ((d < 0) if low else (d > 0)) else "−") + lab)
    return out


# ---------------- 2쪽: 실거래 ----------------
ac = pd.read_csv(os.path.join(F3, "14_R1_자기상관.csv"), encoding="utf-8-sig").set_index("지수")
sh = pd.read_csv(os.path.join(F3, "16_반반지수_신뢰도.csv"), encoding="utf-8-sig")
ld = pd.read_csv(os.path.join(F3, "14_X1_선행상관.csv"), encoding="utf-8-sig")
ld.columns = ["시차", "상관"]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
for k, c in (("R-ONE", NAVY), ("T1 실시간", ORANGE), ("T1 실시간 MA3", "#E9A23B")):
    ax[0].plot(range(1, 7), ac.loc[k].values, marker="o", color=c, label=k.replace("T1 실시간", "실거래 지수"))
ax[0].axhline(0, color="gray", lw=0.6)
ax[0].set_xlabel("몇 달 전과 비교")
ax[0].set_title("① 월 변화의 자기상관\nR-ONE은 지난달 흐름이 이어지고, 실거래는 거의 0", loc="left", fontsize=11)
ax[0].legend(frameon=False, fontsize=9)
s2 = sh[sh.시도 != "중앙값"].sort_values("월 거래(중위)")
ax[1].scatter(s2["월 거래(중위)"], s2["반반 상관(월 변화)"], color=ORANGE, label="월 변화")
ax[1].scatter(s2["월 거래(중위)"], s2["반반 상관(6개월 변화)"], color=NAVY, label="6개월 변화")
for _, r in s2.iterrows():
    ax[1].annotate(r.시도, (r["월 거래(중위)"], r["반반 상관(월 변화)"]), fontsize=7.5, color="gray")
ax[1].set_xscale("log")
ax[1].set_xlabel("시도 월 거래 수 (로그)")
ax[1].set_ylabel("거래를 반으로 나눠 만든 두 지수의 상관")
ax[1].set_title("② 지수 신뢰도: 월 변화는 반쯤 잡음(중앙 0.31),\n6개월 변화는 믿을 만함(0.85). 거래 적은 지역일수록 불안정", loc="left", fontsize=11)
ax[1].legend(frameon=False, fontsize=9)
ax[2].plot(ld.시차, ld.상관, color=TEAL, marker="o")
ax[2].axvline(3, color=ORANGE, ls="--")
ax[2].set_xlabel("실거래 지수가 R-ONE보다 몇 달 앞서나 (+ = 앞섬)")
ax[2].set_title("③ 실거래 6개월 변화는 R-ONE을 약 3개월 앞섬\n(상관 최고 0.75 at +3)", loc="left", fontsize=11)
P2_FIG = img(fig)
mc = pd.read_csv(os.path.join(F3, "09_평가지표_비교.csv"), encoding="utf-8-sig")
mc = mc[~mc.실행.str.contains("견고")]
Y_TBL = "<table class='t'><tr>" + "".join(f"<th>{c}</th>" for c in ["Y (예측 대상)", "MAE 개선%<br>(0예측 대비)", "급등 ROC-AUC", "급등 F1", "급등 BSS", "급락 ROC-AUC", "급락 F1", "급락 BSS"]) + "</tr>"
for _, r in mc.iterrows():
    cl = "base" if r.실행.startswith(("F_v1", "A ")) else ""
    Y_TBL += f"<tr class='{cl}'><td class='n'>{r.실행}</td>" + "".join(f"<td>{r[c]}</td>" for c in ["MAE 개선%", "급등 ROC-AUC", "급등 F1", "급등 BSS", "급락 ROC-AUC", "급락 F1", "급락 BSS"]) + "</tr>"
Y_TBL += "</table><p class='cap'>F_v3(11/25~29) 결과. 괄호 = AR(자기 과거만) 성적. R-ONE 줄(노랑)은 같은 지표로 본 비교 기준. 급등·급락 기준은 실거래 Y마다 '직전 60개월 평균 ± 1표준편차'.</p>"
YR = [n for n in NAMES if n.startswith("Y")]

# ---------------- 3쪽: 정책 ----------------
d11 = pd.read_csv(os.path.join(OUT, "모형입력표_S11_전체추가.csv"), encoding="utf-8-sig")
se = d11[d11.region == "서울"].set_index("결정월")
se.index = pd.PeriodIndex(se.index, freq="M").to_timestamp()
V078 = [c for c in se.columns if c.startswith("V078")][0]
fig, ax = plt.subplots(figsize=(14, 3.8))
ax.step(se.index, se[V078], where="post", color=NAVY, lw=2, label="중간발표 정책 V078 (LTV·DSTI 규제 변경 12개월 합)")
for c, col in (("V090_정책_대출기조_Δ12", ORANGE), ("V091_정책_세제기조_Δ12", TEAL), ("V092_정책_임대차기조_Δ12", "#C85A8E")):
    ax.step(se.index, se[c], where="post", color=col, lw=1.4, label="새 정책 " + c.split("_")[2])
ax.axhline(0, color="gray", lw=0.6)
ax.axvspan(pd.Timestamp("2021-01-01"), se.index.max(), color="#F6F6F6")
ax.text(pd.Timestamp("2021-02-01"), ax.get_ylim()[1] * 0.9, "평가 기간", color="gray")
ax.legend(frameon=False, fontsize=9, ncol=2, loc="lower left")
ax.set_title("정책 변수는 17개 시도가 모두 같은 값(전국 공통)이고, 계단처럼 드물게 바뀐다 (+ = 강화)", loc="left", fontsize=11)
P3_FIG = img(fig)
POL = [n for n in NAMES if code(n) in ("S00", "S02", "S03", "S04", "S10")]

# ---------------- 4쪽: 비정형 ----------------
UNS = [n for n in NAMES if code(n) in ("S00", "S05", "S06", "S07", "S08", "S09", "S11", "S12")]
dg = DG.copy()
dg["변수"] = dg["변수"].str.replace("V078_LTV·DSTI규제변경더미(사용자제공_Demand_index_최근12개월 변경 합", "V078 LTV·DSTI 규제 변경", regex=False)
dg = dg.rename(columns={c: c for c in dg.columns})
rank_col = [c for c in dg.columns if c.startswith("ET")][0]
DG_TBL = "<div class='scroll'><table class='t'><tr>" + "".join(f"<th>{c}</th>" for c in dg.columns) + "</tr>"
for _, r in dg.iterrows():
    DG_TBL += "<tr>" + "".join(f"<td class='{'n' if i < 2 else ''}'>{'' if pd.isna(x) else x}</td>" for i, x in enumerate(r.values)) + "</tr>"
DG_TBL += "</table></div><p class='cap'>학습 결측률이 높으면 중앙값으로 채워져 정보가 사라짐 · 지역 차이 몫 0 = 전국 공통 · 기존 정보 중복 R² = 중간발표 47개 + 과거 흐름으로 선형 설명되는 비율 · 순위는 2016.07~2020.06 결정월로 ET 급락 모형 한 번 학습한 중요도 (참고 줄의 R² 1.00은 자기 자신이 기존 변수라서).</p>"



# ---------------- 5쪽: 변수 조정 ----------------
ADEF = {"S00": ("—", 47, "비교 기준 (중간발표 입력)"),
        "S13": ("기준에서 15개 삭제", 32, "변수 조정: 중간발표 입력에서 줄이면?"),
        "S10": ("+ 실거래 X + 새 정책", 53, "최종 모형 ①"),
        "S14": ("S10에서 15개 삭제", 38, "최종 모형을 줄이면? (final1_B32와 같은 열)"),
        "S12": ("+ 실거래 X + 새 정책 + 심리 지역차", 55, "최종 모형 + 심리 지역차"),
        "S15": ("S12에서 15개 삭제", 40, "가장 좋은 조합을 줄이면?"),
        "S16": ("경제변수 전부 삭제", 0, "모멘텀(자기 과거 1·3·6개월)만으로는?"),
        "S17": ("④ 임대시장 수급 4개만 남김", 4, "모멘텀 + ④만이면?")}
ADJ_DEF = "<table class='t'><tr><th>실험</th><th>기준 대비 바꾼 것</th><th>경제·추가 변수 수</th><th>알고 싶은 것</th></tr>" + "".join(
    f"<tr class='{'base' if e == BASE else ''}'><td class='n'>{e}</td><td style='text-align:left'>{ADEF[code(e)][0]}</td><td>{ADEF[code(e)][1]}</td>"
    f"<td style='text-align:left;white-space:normal;min-width:260px'>{ADEF[code(e)][2]}</td></tr>" for e in ADJ) + "</table>"
ADJ_KEY = key_table(ADJ)
PAIRS = [(a, b) for a, b in (("S13", "S00"), ("S14", "S10"), ("S15", "S12")) if any(code(n) == a for n in NAMES)]
nm = {code(n): n for n in NAMES}
ADJ_PAIR = "<table class='t'><tr><th>짝</th>" + "".join(f"<th>{k[3]}</th>" for k in KEYS) + "</tr>"
for a, b in PAIRS:
    ADJ_PAIR += f"<tr><td class='n'>{a} − {b}</td>"
    for task, mo, met, _ in KEYS:
        ADJ_PAIR += cell(v(nm[a], task, mo, met), v(nm[b], task, mo, met), lower=met in ("MAE", "RMSE", "Brier"), sig=SIG.get(met, 0.01))
    ADJ_PAIR += "</tr>"
ADJ_PAIR += "</table><p class='cap'>큰 숫자 = 줄인 쪽 값, 작은 숫자 = 원래 대비 차이. 초록·빨강 = 유의미한 개선·악화(±2σ 밖).</p>"
ADJ_LEAD = ("결과: 32개로 줄이면 <b>경보(급등·급락 확률)는 좋아지고 변화율 오차는 나빠진다</b>. 급락 F1(XGB)은 세 짝 모두 +0.05~0.06으로 유의미한 개선, "
            "변화율 ET 오차는 +0.017~0.019로 악화. 가장 좋은 조합은 <b>S15</b>(최종 모형 + 심리 지역차를 32개로: 급락 PR-AUC 0.752 → 0.776, F1 0.632 → 0.677). "
            "'모멘텀 + ④'는 모멘텀만보다 낫지만(ET 0.898 → 0.816, 원래 결과 0.91배와 같은 크기) 경제변수 47개 전체(0.670)에는 크게 못 미친다.")
ADJ_NOTE = "".join(f"<li>{x}</li>" for x in [
    "<b>경보가 좋아지는 이유(가능성):</b> 지운 15개는 거의 같은 움직임의 변수 묶음(금리 5개, 인구·세대수, 가계신용·가계대출, 거래량 2개)과 자료 품질이 낮은 것. 같은 정보가 여러 열로 흩어져 있으면 나무가 그 사이에서 갈라지며 확률이 덜 또렷해지는데, 묶음을 하나로 남기면 급락 신호(심리·실거래·전세)가 더 자주 쓰인다.",
    "<b>변화율이 나빠지는 이유(가능성):</b> 지운 변수가 기존 모형 기여의 15~20%(SHAP)를 차지했다. 소득·GRDP·금리 수준처럼 느리게 움직이는 변수가 변화율의 '크기'를 맞추는 데 쓰였을 수 있다.",
    "<b>예전 '줄이면 나빠진다'(F_v4 SHAP 상위 10·20·30개)와 다른 점:</b> 그때는 2020년 이전 성과 순위로 골라 국면이 바뀌자 무너졌고, 이번은 성과를 보기 전에 '중복·자료 품질' 기준으로 골랐다 → 줄이는 <b>방식</b>이 중요하다.",
    "<b>모멘텀만(S16)은 AR보다도 나쁘다</b>(ET 0.898 vs AR 0.771). 경제변수 47개가 ET 오차를 0.898 → 0.670으로 25% 줄인다 = 경제변수의 몫이 크다. 원래 시험(연 1회 재학습)에서 전체 추가 효과가 작게(0.97배) 나온 것은 재학습 주기·학습창 차이로 보인다.",
    "<b>발표 메시지 후보:</b> '변수를 중복 기준으로 정리하면 조기경보는 좋아지지만 변화율 예측과 맞바꾼다 — 목적이 경보면 32개, 변화율이면 47개.' 어느 쪽을 최종으로 할지는 팀 합의가 필요하다.",
    "주의: 한 번 실행(난수 하나) 결과다. 급등 PR-AUC 개선(+0.014~0.016)은 유의미 경계선이다."])

# ---------------- 6쪽: 시도 전체 목록 ----------------
import sys as _sys
_sys.path.insert(0, HERE)
from attempts_data import AFTER, BEFORE, NOTDONE, CATS  # noqa: E402
AFTER = sorted(AFTER, key=lambda r: r[0].replace("월 초", "/01")[:5])
JUDGE = {"채택": "#2E8B57", "실패": "#C0392B", "효과": "#7F8C8D", "악화": "#C0392B", "폐기": "#C0392B", "제외": "#B9892A", "보류": "#B9892A", "철회": "#C0392B"}


def jtag(j):
    col = next((c for k, c in JUDGE.items() if j.startswith(k)), "#5D6D7E")
    return f"<span class='tag' style='background:{col}'>{j}</span>" if j not in ("—", "") else "—"


def att_table(rows, cols):
    h = "<div class='scroll'><table class='t att'><tr>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>"
    for r in rows:
        h += "<tr>"
        for i, x in enumerate(r):
            if cols[i] == "판정":
                h += f"<td style='text-align:center'>{jtag(x)}</td>"
            else:
                h += f"<td style='text-align:left;white-space:{"nowrap" if i < 2 else "normal"}'>{x}</td>"
        h += "</tr>"
    return h + "</table></div>"


n_ok = sum(r[4].startswith("채택") for r in AFTER)
n_no = sum(r[4].startswith(("실패", "효과", "악화", "폐기", "제외")) for r in AFTER)
ATT_AFTER = att_table(AFTER, ["날짜", "분류", "무엇을 했나", "결과 (원문 수치)", "판정", "왜"])
ATT_BEFORE = att_table(BEFORE, ["버전·날짜", "분류", "무엇을 했나", "결과 (원문 수치)", "판정"])
ATT_NOT = "<table class='t'><tr><th>계획했던 것</th><th>안 한 이유</th></tr>" + "".join(
    f"<tr><td class='n' style='font-weight:normal'>{a}</td><td style='text-align:left;white-space:normal'>{b}</td></tr>" for a, b in NOTDONE) + "</table>"
ATT_CATS = "<div class='cols'>" + "".join(f"<div class='card'><h4>{a}</h4><p style='font-size:13.5px;line-height:1.55;margin:4px 0'>{b}</p></div>" for a, b in CATS) + "</div>"

# ---------------- HTML ----------------
CSS = """
body{font-family:'Malgun Gothic','Apple SD Gothic Neo',sans-serif;margin:0;background:#F4F5F7;color:#1d2333}
header{background:#1F2A44;color:#fff;padding:18px 28px}header h1{margin:0;font-size:22px}header p{margin:4px 0 0;color:#C9D1E3;font-size:13px}
nav{display:flex;gap:4px;padding:0 24px;background:#1F2A44;position:sticky;top:0;z-index:5;flex-wrap:wrap}
nav button{background:#2D3A5C;color:#DDE3F0;border:0;padding:10px 16px;font-size:14px;cursor:pointer;border-radius:6px 6px 0 0;font-family:inherit}
nav button.on{background:#F4F5F7;color:#1F2A44;font-weight:bold}
section{display:none;padding:22px 30px;max-width:1500px}section.on{display:block}
h2{margin:0 0 6px;font-size:21px}h3{font-size:16px;margin:24px 0 8px;border-left:4px solid #D9692B;padding-left:8px}
.lead{background:#fff;border-left:5px solid #1F2A44;padding:12px 16px;margin:10px 0 16px;font-size:15px;line-height:1.6}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:16px}.card{background:#fff;border-radius:8px;padding:12px 16px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
.card h4{margin:2px 0 6px;font-size:14.5px}.card ul{margin:4px 0;padding-left:18px;line-height:1.55;font-size:13.5px}
.ok{border-top:4px solid #2E8B57}.no{border-top:4px solid #C0392B}.mid{border-top:4px solid #E9A23B}
img{max-width:100%;background:#fff;border-radius:8px;padding:6px;box-sizing:border-box}
table.t{border-collapse:collapse;background:#fff;font-size:12.5px;margin:6px 0}table.t th{background:#1F2A44;color:#fff;padding:6px 8px;font-weight:normal;border:1px solid #3A4766}
table.t th.g{background:#2D3A5C}table.t th.s{background:#DCE3EF;color:#1F2A44;font-size:11.5px}
table.t td{padding:5px 8px;border:1px solid #E1E4EA;text-align:right;white-space:nowrap}table.t td.n{text-align:left;font-weight:bold;white-space:normal;min-width:230px}
tr.base td{background:#FFF4CC!important}td.up{background:#E3F4E8}td.dn{background:#FBE3E1}td.eq{color:#555}td.na{color:#bbb;text-align:center}
.d{display:block;font-size:10px;color:#666}.d.s{display:inline;margin-left:4px}
.scroll{overflow-x:auto;max-width:100%}table.full td{font-size:11.5px}
table.att td{font-size:12px;vertical-align:top}table.att td:nth-child(3){min-width:230px}table.att td:nth-child(4){min-width:260px}table.att td:nth-child(6){min-width:200px}h4.tl{margin:14px 0 2px;font-size:14px;color:#1F2A44}.cap{font-size:12px;color:#666;margin:2px 0 14px}.tag{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;margin:1px;color:#fff}
.tg{background:#2E8B57}.tr{background:#C0392B}.ty{background:#B9892A}
"""


def tags(e, base=None):
    vs = verdict(e, base)
    if not vs:
        return "<span class='tag' style='background:#999'>유의미한 차이 없음</span>"
    return "".join(f"<span class='tag {'tg' if x[0] == '+' else 'tr'}'>{x[1:]} {'유의미한 개선' if x[0] == '+' else '유의미한 악화'}</span>" for x in vs)


def p(e, task, mo, met):
    return v(e, task, mo, met)


s01 = [n for n in NAMES if code(n) in ("S01", "S10")]
nm = {code(n): n for n in NAMES}
DEF = {"S00": ("—", 47, "비교 기준 = 중간발표 모형의 입력 그대로"),
       "S01": ("+ 실거래 X (3열)", 50, "실거래 지수를 X로 넣으면 좋아지나?"),
       "S02": ("− 중간 정책 V078 (1열)", 46, "중간발표 정책을 빼면 나빠지나? = 중간 정책의 몫"),
       "S03": ("− 중간 정책 V078, + 새 정책 (3열)", 49, "새 정책이 중간 정책보다 나은가? (교체)"),
       "S04": ("+ 새 정책 (3열), V078 유지", 50, "두 정책을 같이 쓰면?"),
       "S05": ("+ 심리 지역차 (2열)", 49, "시도 심리가 전국보다 나쁜 정도가 도움이 되나?"),
       "S06": ("+ 규제지역 (5열)", 52, "규제지역 지정·실효 LTV가 도움이 되나?"),
       "S07": ("+ 역전세 (1열)", 48, "역전세 비율이 도움이 되나?"),
       "S08": ("+ 유튜브 (5열)", 52, "유튜브 제목 지수가 도움이 되나?"),
       "S09": ("+ 네이버 검색량 (4열)", 51, "월세·전세사기·역전세 검색량이 도움이 되나?"),
       "S10": ("+ 실거래 X (3열) + 새 정책 (3열)", 53, "최종 모형 ① 재현"),
       "S11": ("+ 위 새 변수 전부 (19열, 네이버 제외)", 66, "다 넣으면?"),
       "S12": ("+ 실거래 X + 새 정책 + 심리 지역차 (8열)", 55, "최종 모형에 심리 지역차를 더하면?"),
       "S13": ("− 중복·자료 품질 15개 (32개 세트)", 32, "변수를 줄이면 좋아지나? (짝: S00)"),
       "S14": ("S10에서 − 15개", 38, "최종 모형을 줄이면? (짝: S10)"),
       "S15": ("S12에서 − 15개", 40, "가장 좋은 조합을 줄이면? (짝: S12)"),
       "S16": ("− 경제변수 47개 전부", 0, "자기 과거 흐름(모멘텀)만으로는?"),
       "S17": ("− 경제변수, ④ 임대시장 수급 4개만 남김", 4, "모멘텀 + 임대시장 수급만이면? (짝: S16)")}
PAIR = {"S14": "S10", "S15": "S12", "S17": "S16"}
GHEAD = {"S01": "실거래 데이터 (2쪽)", "S02": "정책 지수 (3쪽)", "S05": "비정형·새 데이터 (4쪽)", "S10": "조합", "S13": "변수 줄이기 (5쪽)"}
MAP = ("<table class='t'><tr><th>실험</th><th>기준 대비 바꾼 것</th><th>변수 수</th><th>알고 싶은 것</th>"
       "<th>결과 (기준 대비, 변화율 E2 · 급등 E1 · 급락 XGB)</th></tr>")
for e in S:
    c, n, q = DEF[code(e)]
    if code(e) in GHEAD:
        MAP += f"<tr><td colspan=5 style='text-align:left;background:#E8ECF4;font-weight:bold;color:#1F2A44'>{GHEAD[code(e)]}</td></tr>"
    res = "<span class='tag' style='background:#B9892A'>비교 기준</span>" if e == BASE else tags(e)
    if code(e) in PAIR:
        res = f"<span style='font-size:11px;color:#666'>S00 대비</span> {res}<br><span style='font-size:11px;color:#666'>짝 {PAIR[code(e)]} 대비</span> " + tags(e, nm[PAIR[code(e)]])
    MAP += (f"<tr class='{'base' if e == BASE else ''}'><td class='n' style='min-width:200px'>{e}</td><td style='text-align:left'>{c}</td><td>{n}</td>"
            f"<td style='text-align:left;white-space:normal;min-width:260px'>{q}</td><td style='text-align:left'>{res}</td></tr>")
MAP += "</table>"
GRP = [("기준 (S00)", "중간발표 입력 그대로: 경제변수 47개 (금리·통화량·물가·소비심리·전세가격·매매수급·대출태도 등, 중간 정책 V078 포함). 모든 실험에 공통으로 자기 과거 변화(past1·3·6)와 지역 더미가 들어감", "47"),
       ("실거래 X", "우리가 만든 실거래 월세지수(실시간판, 국토부 전월세 330만 건)의 1·3·6개월 변화율", "3"),
       ("중간 정책 V078", "LTV·DSTI 대출 규제 변경 더미의 최근 12개월 합 (중간발표 때 사용, 기준에 포함)", "1"),
       ("새 정책", "정책기조 지수: 정부 발표 60건(71건 중 청약 11건 제외)을 방향×강도로 점수화해 대출·세제·임대차 3갈래 12개월 합", "3"),
       ("심리 지역차", "시도 값 − 전국 평균: 주택시장 소비심리, 매매수급", "2"),
       ("규제지역", "시도 안 규제지역 비중, 투기과열 비중, 규제 국면, 규제비중 6개월 변화, 실효 LTV", "5"),
       ("역전세", "2년 전 같은 집 보증금보다 낮게 계약된 전세 비율 (실거래)", "1"),
       ("유튜브", "부동산 유튜브 제목의 지역 언급 비중, 관심 급증, 감성(시도·전국·지역차)", "5"),
       ("네이버 검색량", "네이버 데이터랩 검색어트렌드 전년동월 변화: 시도 상대 관심, 임차불안, 월세 검색 비중, 월세 일반 (2016~ 월별)", "4"),
       ("32개 세트에서 뺀 15개", "성과를 보기 전에 중복·자료 품질로 고름: 금리 묶음 5개, 인구 ↔ 세대수, 가계신용 ⊃ 가계대출, 거래량 2개, 연간 자료(GRDP·소득), 결측 많은 신축허가, 정책대출, 임금 2개, 매매 실거래", "−15"),
       ("④ 임대시장 수급", "월세·전세 수급, 월세 비중, 거래량 (V005·V006·V032·V035)", "4")]
GRP_TBL = "<table class='t'><tr><th>변수 묶음</th><th>정의</th><th>열 수</th></tr>" + "".join(
    f"<tr><td class='n'>{a}</td><td style='text-align:left;white-space:normal'>{b}</td><td>{c}</td></tr>" for a, b, c in GRP) + "</table>"

html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>시도한 것과 원인 분석 (F_v6)</title><style>{CSS}</style></head><body>
<header><h1>중간발표 이후 시도한 것과 그 원인 분석</h1>
<p>2026-12-04 · 최종 모형(final-model-v4) 코드로 이 PC에서 같은 조건 재실행 · 4년 창 · 6개월 뒤 · 평가 2021.01~2026.03 (63개월 × 17개 시도 = 1,071건) · Y = 부동산원 월세지수</p></header>
<nav><button class="on" onclick="go(0)">1. 한눈에</button><button onclick="go(1)">2. 실거래 데이터 (Y·X)</button><button onclick="go(2)">3. 정책 지수</button>
<button onclick="go(3)">4. 비정형 데이터</button><button onclick="go(4)">5. 변수 조정</button><button onclick="go(5)">6. 해외 데이터</button><button onclick="go(6)">7. 시도 전체 목록</button><button onclick="go(7)">부록. 전체 성적표</button></nav>

<section class="on">
<h2>1. 한눈에 — 무엇이 됐고, 무엇이 안 됐나</h2>
<div class="lead">중간발표 모형 대비 <b>크게 좋아진 것은 없다.</b> 유의미한 개선은 <b>급락 경보</b>에 몰려 있고,
그 원천은 <b>실거래 지수(X)</b>와 <b>심리 지역차</b> 두 가지다(급락 PR-AUC XGB 0.681 → 각각 0.701·0.720, 둘 다 넣은 S12 0.752). 정책 지수는 실거래와 함께 넣을 때 변화율 오차만 조금 줄이고(S10) 경보에는 효과가 없다. 유튜브·규제지역·역전세·네이버 검색량은 유의미한 차이가 없고, 다 넣어도(S11) S12보다 나아지지 않으며 급등·변화율은 오히려 조금 나빠진다.
<br><b>변수 줄이기:</b> 중복·자료 품질로 15개를 지운 32개 세트는 <b>경보가 좋아지고 변화율 오차는 커진다</b>(S15 급락 PR-AUC 0.776·F1 0.677로 전체 최고, 변화율 E2 0.669 → 0.674). 경제변수를 다 빼고 모멘텀만 쓰면(S16) 모든 지표가 크게 나빠진다 → 경제변수 자체는 꼭 필요하다.</div>
<h3>실험 정의 — 모든 실험은 기준(S00)에서 표시한 열만 넣거나 뺀 것</h3>
<p class="cap">예: S01 = 기준 47개 + 실거래 X 3개 = 50개. 모형(Ridge·RF·ET·XGB 등), 학습 방법(4년 창, 매달 다시 학습), 평가 기간은 모든 실험이 같다.
<b>유의미한 개선</b> = 같은 입력을 난수만 바꿔 다시 돌렸을 때 생기는 차이(±2σ: 급락 PR-AUC ±0.014, F1 ±0.024, 변화율 MAE ±0.008)보다 크게 좋아진 것.</p>
{MAP}
<h3>변수 묶음 정의</h3>{GRP_TBL}
<h3>기준 대비 차이 (그림)</h3>{P1_FIG}<p class="cap">S16·S17(모멘텀만)은 차이가 너무 커서(변화율 MAE +0.10~0.14) 그림에서 뺐다. 표에는 있다. 32개 세트는 짝(S00·S10·S12)과 비교한 결과를 위 표에 따로 표시했다.</p>
<h3>핵심 지표 (모든 실험)</h3>{key_table(S)}
<div class="cols"><div class="card"><h4>판단 기준</h4><ul>
<li>같은 입력이라도 난수만 바꾸면 급락 PR-AUC ±0.007, F1 ±0.012, 변화율 MAE ±0.004 정도 움직인다(11/29 재실행 4회).</li>
<li>그래서 ±2σ보다 크면 <b>유의미한 개선(초록)·악화(빨강)</b>, 그 안이면 <b>유의미한 차이 없음(회색)</b>으로 본다.</li>
<li>앙상블: E1 = 트리 3개 평균, E2 = E1과 단순추세(6×직전 1개월 변화)를 반반. 최종 모형은 변화율 E2, 경보 E1을 쓴다. 급락 F1은 XGB 단독이 E1보다 높아(경보를 덜 남발) 둘 다 표시.</li></ul></div>
<div class="card"><h4>발표용 한 줄</h4><ul>
<li>"실거래 데이터는 Y로는 실패했지만, X로 넣자 급락 경보가 좋아졌다."</li>
<li>"비정형 데이터 중 남은 것은 심리 지역차 하나 — 나머지는 자료 기간·지역 해상도·선행성이 부족했다."</li>
<li>"정책 지수는 예측보다 웹페이지의 정책 설명을 위해 만들었고, 예측 효과는 작다."</li>
<li>"해외 비교는 나라마다 임대료 개념·주기가 달라 같은 틀로 비교할 수 없었다."</li></ul></div></div>
<div class="cols" style="margin-top:14px"><div class="card ok"><h4>최종 모형 ①(S10)에 대한 판단</h4><ul>
<li>변화율: E2 0.670 → 0.661, E3 0.650 → 0.639로 <b>유의미한 개선</b>(실거래 X와 새 정책을 같이 넣었을 때만 나타남).</li>
<li>급락: XGB F1 0.573 → 0.614로 개선, PR-AUC는 0.681 → 0.691로 유의미한 차이 없음. 급등은 변화 없음.</li>
<li>즉 최종 모형 = "변화율 오차 조금 + 급락 F1 조금" 좋아진 모형. 중간발표 대비 큰 변화는 아님.</li></ul></div>
<div class="card mid"><h4>더 해 볼 만한 것 (선택)</h4><ul>
<li><b>심리 지역차 추가(S12):</b> 급락 PR-AUC 0.691 → 0.752(유의미한 개선), F1 0.614 → 0.632(차이 작음). 비정형 중 유일하게 효과가 큼.</li>
<li><b>변화율 앙상블 E3(적응가중):</b> 모든 실험에서 E2보다 MAE가 0.01~0.02 낮음(S10: 0.661 vs 0.639). 최종 모형 코드(ensemble_eval)에 이미 있는 방식.</li>
<li><b>변수 32개로 정리(S15, 5쪽):</b> 급락 PR-AUC 0.752 → 0.776, F1 0.632 → 0.677. 대신 변화율 오차가 조금 커짐.</li>
<li>모두 최종 모형 코드 그대로 쓸 수 있어 바꾸기 쉬움 — 팀 합의가 필요.</li></ul></div></div>
</section>

<section>
<h2>2. 실거래 데이터 — Y로는 실패, X로는 성공</h2>
<div class="lead">국토부 전월세 실거래 330만 건으로 월세지수를 직접 만들었다(셀 = 단지×면적 고정효과, 매달 그때까지 자료만 쓰는 실시간판).
<b>Y로 쓰면</b> 지수 만드는 법을 9가지로 바꿔도 R-ONE 수준에 한참 못 미쳤고, <b>X로 넣으면</b> R-ONE을 약 3개월 먼저 알려 주어 급락 경보가 좋아졌다.</div>
{P2_FIG}
<div class="cols"><div class="card no"><h4>왜 Y로는 안 됐나</h4><ul>
<li><b>자기 흐름이 없다.</b> R-ONE은 지난달 변화가 다음 달에도 이어진다(자기상관 0.90). 실거래 지수는 −0.05로 거의 없다. R-ONE 예측력의 약 80%가 이 '자기 흐름'에서 나온다(AR만으로 맞히는 몫).</li>
<li><b>월 변화의 절반은 표본 잡음이다.</b> 거래를 반으로 나눠 지수를 두 개 만들면 월 변화 상관이 0.31(중앙값)에 그친다. 6개월 변화는 0.85로 믿을 만하지만, <b>지난 6개월 → 다음 6개월 상관이 0.31</b>(R-ONE 0.66)이라 과거로 미래를 맞힐 단서가 적다.</li>
<li><b>거래 적은 지역이 더 흔들린다</b>(제주·광주·울산). 17개 시도 중 절반 이상이 월 300~600건.</li>
<li><b>급락이 너무 드물다.</b> 실거래 기준(±3.3%)으로 평가 기간 급락은 20건(1.9%)뿐이라 학습 자체가 안 된다.</li>
<li>지수화 방법(반복임대·층화 중위·헤도닉 이중대체·3개월 평균·12개월·확산·국면)을 바꿔도 같은 결론 → 한계는 방법이 아니라 <b>자료의 성질</b>.</li></ul></div>
<div class="card ok"><h4>왜 X로는 됐나</h4><ul>
<li><b>먼저 움직인다.</b> R-ONE은 조사 표본 지수라 실제 계약 변화를 평균 4개월 늦게, 절반 정도(0.44)만 따라간다. 실거래 6개월 변화는 R-ONE을 약 3개월 앞선다(상관 0.75).</li>
<li><b>잡음이 줄어든 형태로 넣었다.</b> 월 변화가 아니라 1·3·6개월 변화로 넣어, 신뢰도가 높은 3·6개월 변화가 주로 쓰인다(급락 중요도 13위·29위, 1개월 변화는 61위).</li>
<li><b>지역마다 다르다</b>(지역 차이 몫 0.6~0.9) → 전국 공통 변수가 못 주는 '어느 시도가 먼저 꺾이나' 정보.</li>
<li>효과는 <b>급락</b>에 집중: 하락 전환은 실거래가 먼저 보여 주고, 상승은 R-ONE 자기 흐름이 이미 잘 맞히기 때문.</li></ul></div></div>
<h3>실거래를 Y로 쓴 9가지 설계 (F_v3)</h3>{Y_TBL}
<h3>Y = 실거래 지수로 최종 모형 코드 재실행 (모든 모형, 급등·급락 기준 ±3.3%)</h3>
{full_table(YR, '변화율') if YR else ''}{full_table(YR, '급등') if YR else ''}{full_table(YR, '급락') if YR else ''}
<div class="cols"><div class="card no"><h4>읽는 법 — 숫자로 본 실패</h4><ul>
<li><b>변화율:</b> 0예측 대비 개선이 R-ONE은 ET 44%(1.197 → 0.670)인데, 실거래는 RF 15%(2.649 → 2.256)이고 <b>AR(2.261)과 같다</b> → 경제변수 47개가 보태는 것이 거의 없다.</li>
<li><b>단순추세 붕괴:</b> 지난달 변화 × 6 = MAE 5.48 (0예측의 2배). 월 변화에 잡음이 많아 6배 하면 크게 틀린다. 그래서 E2(트리+추세)도 3.26으로 무너짐 — R-ONE에서 쓰던 앙상블을 그대로 못 씀.</li>
<li><b>급락:</b> 63개월 × 17개 시도 중 20건(1.9%)뿐. PR-AUC 0.02~0.04로 무작위(0.019) 수준, BSS가 모두 음수(기준율보다 나쁨).</li>
<li><b>급등:</b> RF PR-AUC 0.46(무작위 0.30)로 조금은 맞히지만, R-ONE 급등(0.82)과는 거리가 멀다.</li>
<li>새 정책을 넣어도(Y02) 그대로 → 문제는 X가 아니라 Y 자체의 성질.</li></ul></div>
<div class="card"><h4>주의</h4><ul><li>Y=실거래는 변동이 R-ONE의 약 2배라 MAE 숫자를 R-ONE 표와 직접 비교하지 않는다(0예측 대비 비율로 비교).</li>
<li>급등·급락 기준 ±3.3% = 평가 전 기간 6개월 변화의 평균 ± 1표준편차(R-ONE ±1%와 같은 원리). 평가 2021.01~2026.02.</li></ul></div></div>
<h3>X에 실거래 추가 (S01) — 모든 모형</h3>{full_table([BASE] + s01, '변화율')}{full_table([BASE] + s01, '급등')}{full_table([BASE] + s01, '급락')}
</section>

<section>
<h2>3. 정책 지수 — 중간발표 정책 vs 새 정책</h2>
<div class="lead"><b>중간발표 정책</b> = V078 LTV·DSTI 규제 변경 더미의 최근 12개월 합(대출 규제만). <b>새 정책</b> = 2016~2026 정부 발표 60건(71건 중 청약 11건 제외)을 방향×강도로 점수화해 대출·세제·임대차 3갈래 12개월 합.
결과: <b>정책을 빼도(S02), 바꿔도(S03), 둘 다 넣어도(S04) 경보 성적에 유의미한 차이가 없다</b>. 새 정책은 실거래 X와 함께 넣었을 때(S10)만 변화율 오차가 유의미하게 줄었다(E2 0.670 → 0.661, E3 0.650 → 0.639). 정책 지수는 예측 개선보다 <b>웹페이지의 정책 설명</b>용으로 만든 것이다.</div>
{P3_FIG}
<h3>네 가지 정책 구성 비교</h3>{key_table(POL)}
<div class="cols"><div class="card mid"><h4>왜 효과가 작은가</h4><ul>
<li><b>전국 공통 변수.</b> 같은 달 17개 시도가 같은 값(지역 차이 몫 0)이라 '어느 시도가 오르나'를 설명하지 못하고, 시점 정보만 준다.</li>
<li><b>시점 정보는 이미 있다.</b> 기존 47개(금리·M2·소비심리·대출태도)로 새 정책 3열의 79~86%가 선형으로 설명된다. 정책이 나오는 시기 = 시장이 과열·냉각된 시기라 같은 시간 흐름을 담는다.</li>
<li><b>드물고 계단 모양.</b> 10년 60건, 12개월 합이라 몇 달에 한 번 바뀐다. 4년 학습창에 독립적인 변화가 몇 번 없다.</li>
<li><b>방향이 국면마다 다르다.</b> 강화는 오를 때 나오고(사후 대응), 완화는 내릴 때 나온다 → 원인보다 결과에 가까움. 학습기 상관 0.18~0.44, 평가기 0.38~0.51로 시장과 같이 움직인다.</li>
<li><b>사후 선별 가능성</b>(정책지수 문서도 명시): 목록을 2026년에 만들어 영향이 컸던 정책 쪽으로 쏠렸을 수 있다.</li></ul></div>
<div class="card"><h4>정책 두 지수 비교</h4><ul>
<li>중간 V078: 대출 규제만, 사용자 제공 더미, 강도 구분 없음. 2014~15 완화 → 2017~21 강화 → 2023 소폭 완화 → 2025~26 다시 강화. 새 정책보다 변화 폭이 작고 덜 자주 바뀜.</li>
<li>새 정책: 대출 34·세제 15·임대차 11건(청약 11건은 제외), 강도 1~3. 세제·임대차까지 포함해 웹페이지에서 "어떤 정책이 월세에 어떤 방향 신호를 주나"를 설명할 수 있다.</li>
<li>모형 안 순위(급락 ET): 세제 4위, 임대차 12위, 대출 40위, V078 45위 — 트리가 자주 쓰지만 성적 차이로는 안 나타남 = 다른 변수로 대체 가능한 정보.</li>
<li>발표 메시지: "정책은 예측력보다 해석·설명 도구. 같은 방향 신호(임대차 강화 → 월세 상승 쪽)를 준다."</li></ul></div></div>
<h3>정책 실험 — 모든 모형</h3>{full_table(POL, '변화율')}{full_table(POL, '급등')}{full_table(POL, '급락')}
</section>

<section>
<h2>4. 비정형·새 데이터 — 심리 지역차만 남았다</h2>
<div class="lead">문헌에서 월세·집값 선행지표로 거론되는 것들을 지금 자료로 만들 수 있는 만큼 만들어 하나씩 넣었다. <b>심리 지역차</b>(시도 소비심리 − 전국 평균)만 급락 경보를 유의미하게 올렸고,
유튜브·규제지역·역전세·네이버 검색량은 효과가 없었다(네이버는 12/06 원자료를 받아 S09로 같은 조건에서 다시 돌림). 전부 넣으면(S11) 급락은 S12(실거래+정책+심리)와 비슷하고, 급등·변화율은 조금 나빠진다 → 늘어난 몫은 실거래·심리 덕분이고 나머지는 잡음.</div>
<h3>비정형 실험 — 핵심 지표</h3>{key_table(UNS)}
<h3>변수 진단 — 왜 도움이 됐나 / 안 됐나</h3>{DG_TBL}
<div class="cols">
<div class="card ok"><h4>심리 지역차 — 효과 있음</h4><ul>
<li>소비심리 '수준'은 이미 1위 변수지만, <b>"우리 시도가 전국보다 얼마나 비관적인가"</b>는 트리가 스스로 만들기 어려운 상대값이다(두 변수의 차).</li>
<li>지역 차이 몫 1.0(순수 지역 정보), 평가기 Y 상관 0.52, 급락 구분력 0.33, 모형 중요도 2위.</li>
<li>선형으로는 기존 변수와 96% 겹치는데도 트리에서 도움 → '정보가 새로워서'가 아니라 <b>모양을 바꿔 줘서</b> 쓸모 있음.</li></ul></div>
<div class="card no"><h4>유튜브 제목 — 효과 없음</h4><ul>
<li><b>자료 기간 부족</b>: 영상이 2017~2018년부터라 첫 평가 달의 4년 학습창에서 23~94%가 비어 있다(중앙값으로 채워짐).</li>
<li><b>지역 해상도 부족</b>: 지역 언급이 서울 6,579개·경기 1,596개에 몰리고 지방은 15~370개.</li>
<li><b>선행하지 않음</b>: 감성은 하락과 '같이' 움직인다(평가기 상관 0.51, 학습기 −0.27로 부호도 뒤집힘).</li></ul></div>
<div class="card no"><h4>규제지역·실효 LTV — 효과 없음</h4><ul>
<li>지정·해제는 시장이 이미 오른 뒤에 나오는 <b>후행</b> 조치이고, 몇 년에 한 번 바뀌는 계단형.</li>
<li>평가기 Y 상관 −0.07~0.37, 급락 구분력 0.05~0.19로 약함. 중요도 17~63위.</li></ul></div>
<div class="card no"><h4>역전세 — 효과 없음</h4><ul>
<li>2년 전보다 낮은 보증금 계약 비율 = 전세가격 하락의 결과. 기존 47개 변수로 81%가 설명된다(특히 전세가격지수 V026).</li>
<li>학습창 안에서는 중요도 3위로 자주 쓰이지만, V026이 같은 정보를 이미 주어 성적은 그대로.</li></ul></div>
<div class="card no"><h4>네이버 검색량 — 효과 없음 (S09, 12/06 재실행)</h4><ul><li>데이터랩 검색어트렌드 4열(모두 전년동월 변화): 시도 상대 관심('&lt;지역&gt; 월세' − 전국), 임차불안(전세사기·역전세·깡통전세 등), 월세 검색 비중(월세 ÷ (월세 + 전세)), 월세 일반. 2016~ 월별, 결정월 s에 s−1월 값.</li><li>결과: 급락 XGB PR-AUC 0.681 → 0.674, F1 0.573 → 0.581, 변화율 ET MAE 0.670 → 0.683 → 좋아지지 않음 (11/07 팀원 시험 '오차 ±0.01'과 같은 결론).</li><li><b>전국 계열 3개</b>는 17개 시도가 같은 값이고, 기존 47개 + 과거 월세로 76~92%가 설명된다(중복 R²) → 소비심리·전세 변수와 같은 정보.</li><li><b>시도 상대 관심</b>만 지역 정보(지역 차이 몫 0.72)인데, Y 상관이 학습기 0.06 → 평가기 0.44로 바뀜 → 학습창에서 배울 신호가 없었다. 모형 중요도 54개 중 29~53위.</li></ul></div>
<div class="card mid"><h4>전부 넣기(S11) — 급락은 좋지만 그건 실거래·심리 몫</h4><ul>
<li>급락 XGB PR-AUC 0.747·F1 0.678로 높지만, 실거래+정책+심리만 넣은 S12(0.752·0.632)와 PR-AUC는 같은 수준 → 규제·역전세·유튜브가 더해 준 것은 없다.</li>
<li>대신 급등 ET PR-AUC 0.808 → 0.779, 변화율 ET MAE 0.670 → 0.680으로 나빠짐: 4년 학습창(약 800행)에 변수 66개 → 쓸모없는 변수에도 나무가 갈라짐.</li>
<li>반대로 변수를 줄이면(F_v4, 2020년 이전 SHAP 순위 상위 10·20·30개) 더 나빠졌다(급락 PR-AUC 0.751 → 0.660, 오차 0.673 → 0.752) → 국면마다 쓸모 있는 변수가 달라, 미리 고르기 어렵다.</li></ul></div></div>
<h3>비정형 실험 — 모든 모형</h3>{full_table(UNS, '변화율')}{full_table(UNS, '급등')}{full_table(UNS, '급락')}
</section>

<section>
<h2>5. 변수 조정 — 줄이면 좋아지나?</h2>
<div class="lead">'변수를 조정했더니 좋아졌다'는 결과가 두 가지 있었다. ① 47개 중 중복·약한 15개를 지운 <b>32개 세트</b>(변수 조정 성과 비교 보고서, 최종 브랜치에도 B32 비교로 들어감), ② 월세 모멘텀에 <b>④ 임대시장 수급 동인만</b> 더한 모형(experiment_JP, 11/28).
같은 코드·같은 평가(4년 창, 2021.01~2026.03, XGB 포함)로 이 PC에서 다시 돌렸다. {ADJ_LEAD}</div>
<h3>실험 정의</h3>{ADJ_DEF}
<h3>핵심 지표</h3>{ADJ_KEY}
<p class="cap">S13·S14·S15는 각각 S00·S10·S12와 비교해야 한다(표의 차이는 모두 S00 기준). 짝끼리의 차이는 아래 '짝 비교' 표.</p>
<h3>짝 비교 — 32개로 줄였을 때의 차이 (줄인 것 − 원래)</h3>{ADJ_PAIR}
<div class="cols">
<div class="card"><h4>변수 조정(32개 세트) — 무엇을 지웠나</h4><ul>
<li>금리 묶음 5개(주담대·전세대출·비은행 금리, CD금리 → 기준금리 V043로 대표), 같은 표 계열(인구 ↔ 세대수), 가계신용 ⊃ 가계대출, 전체 거래 ⊃ 매매 거래.</li>
<li>연간 자료 2개(1인당 GRDP·소득, 12개월 시차), 서울에만 값이 있는 신축허가(결측 94%), 2016-08 시작 정책대출, 잡음 많은 임금 2개, 미래 정보 위험이 있는 매매 실거래(V007).</li>
<li>삭제 목록은 성능을 보기 전에 결정 로그·상관·결측으로 정함(보고서 명시) → 사후 선별 위험이 작다.</li>
<li>원 보고서 결과(XGB 제외, 평가 창별 전체): 급등 PR-AUC RF 0.804 → 0.830, 변화율 ET 0.682 → 0.678. 336칸 중 유의하게 좋아진 칸 50, 나빠진 칸 12 (다중비교 보정 없음).</li></ul></div>
<div class="card"><h4>동인별 추가(experiment_JP) — 무엇을 했나</h4><ul>
<li>main 기준 코드로 연 1회 재학습, 2021~2025 평가, 6개월 변화율 RMSE. 모멘텀(M1)만 vs M1 + 동인 하나씩.</li>
<li>17개 시도 ET: M1 + 전체 0.97배, <b>M1 + ④ 0.91배 (5년 중 4년 개선)</b>, ③ 금융 1.03배, ⑥ 거시 1.01배. 롤링 5년 창에서 M1 + ④ RMSE 1.182로 가장 낮음.</li>
<li>선형 모형은 변수를 더할수록 크게 나빠짐(③ 1.84배) — 트리는 쓸모없는 변수를 견디지만 선형은 못 견딤.</li></ul></div></div>
<div class="card" style="margin-top:14px"><h4>해석</h4><ul>{ADJ_NOTE}</ul></div>
<h3>변수 조정 — 모든 모형</h3>{full_table(ADJ, '변화율')}{full_table(ADJ, '급등')}{full_table(ADJ, '급락')}
</section>

<section>
<h2>6. 해외 데이터 — 왜 하지 않았나</h2>
<div class="lead">서울을 세계 도시와 비교하려고 22개 도시의 임대료·집값·변수 자료를 조사하고 10개 도시 원자료 63개 파일을 실제로 받았다(11/04).
하지만 <b>나라마다 임대료를 재는 기준이 달라</b> 같은 모형 틀로 비교하면 '도시 차이'가 아니라 '통계 차이'를 비교하게 된다. 팀 규모에 비해 정합 작업이 너무 커서 11/24 제외했다.</div>
<table class="t"><tr><th>등급</th><th>조건</th><th>도시</th></tr>
<tr><td class="n">A (10)</td><td style="text-align:left">도시 단위 월별 임대료 + 집값 + 금액 수준 모두 공식</td><td style="text-align:left">뉴욕·LA·샌프란시스코·시카고·보스턴·마이애미·시애틀·런던·홍콩·도쿄</td></tr>
<tr><td class="n">B (8)</td><td style="text-align:left">분기별이거나 우회 필요</td><td style="text-align:left">더블린·파리·베를린·싱가포르·시드니·멜버른·토론토·밴쿠버</td></tr>
<tr><td class="n">C (4)</td><td style="text-align:left">임대료 연 1회 또는 공식 지수 중단</td><td style="text-align:left">암스테르담·스톡홀름·타이베이·오클랜드</td></tr></table>
<div class="cols">
<div class="card no"><h4>① 임대료 개념이 다르다</h4><ul>
<li><b>CPI형</b>(기존 세입자 전체, 매우 느림): 미국 BLS·도쿄·토론토. 도쿄 CPI 임대료는 거의 0%로 움직이지 않음.</li>
<li><b>신규계약·호가형</b>(빠름): Zillow ZORI, 홍콩 RVD, 런던 PIPR 일부, 오클랜드 보증금 신고.</li>
<li><b>한국 R-ONE</b>은 조사원 표본 지수(그 중간). 같은 '월세 6개월 변화'라도 개념이 달라 급등·급락 기준을 같이 쓸 수 없다.</li></ul></div>
<div class="card no"><h4>② 주기·기간이 다르다</h4><ul>
<li>월별 공식 자료는 A등급 10곳뿐 → 비교하려면 <b>분기</b>로 낮춰야 하고, 그러면 학습 표본이 1/3로 준다.</li>
<li>임대료 시작: Zillow·런던 2015~, 싱가포르 2004~, 대만 2020~. 시드니는 2021년 공식 집값 지수 중단, 오클랜드 임대료 지수 2025.10 중단.</li></ul></div>
<div class="card no"><h4>③ 제도·정책 단절</h4><ul>
<li>임대료 상한·동결: 베를린(2020~21, 위헌 무효), 파리(2019~), 더블린·토론토(상한제), 스톡홀름(협상제로 거의 안 움직임).</li>
<li><b>한국은 전세</b>가 있어 연 임대수익률이 구조적으로 낮다(서울 약 2.3%, 미국 30개 대도시 평균 5.5%) → '월세'의 시장 위치가 다르다.</li></ul></div>
<div class="card no"><h4>④ 설명변수와 접근성</h4><ul>
<li>기준 47개 변수 중 상당수(수급동향·소비심리·전환율·월세비중)는 한국 고유 통계 → 해외에는 대응 변수가 없다. 공통으로 구할 수 있는 것은 금리·물가·실업·인허가·인구 정도이고, 그것도 대부분 <b>국가 단위</b>.</li>
<li>접근 문제: 도쿄 장기 임대료(e-Stat 자동 접근 불가), IMF 대출규제 iMaPP(403 차단), 미국 2025.10 임대료 CPI 결측(셧다운).</li></ul></div></div>
<div class="card" style="margin-top:14px"><h4>그래도 해 본 것 (11/07)</h4><ul>
<li>미국 30개 대도시에 Zillow 임대료 지수로 같은 코드를 돌림 → 트리 모형이 AR을 이기고, 이득이 급등·둔화 순위에 몰리는 <b>같은 구조</b>가 나옴. 단 2022년 전환기에는 한국과 달리 AR이 더 나았음.</li>
<li>즉 '틀은 옮겨지지만, 같은 기준의 비교는 불가' — 발표에서는 해외를 정량 비교 대신 <b>한계·향후 과제</b>로 언급.</li></ul></div>
</section>

<section>
<h2>7. 시도 전체 목록 — 해 본 것, 된 것, 안 된 것</h2>
<div class="lead">중간발표 이후 팀이 해 본 시도는 <b>{len(AFTER)}건</b>이고, 그중 채택은 <b>{n_ok}건</b>, 실패·효과 없음은 <b>{n_no}건</b>이다.
중간발표 전에도 {len(BEFORE)}가지를 시험했다(v1~v19, 10차 튜닝 등). 남은 개선은 <b>실거래 X·심리 지역차(급락)</b>, <b>정책 3열(변화율, 작게)</b>, <b>앙상블</b>이다.
줄이기·바꾸기·새 자료 대부분은 효과가 없었고, 그 이유는 자료 기간·지역 해상도·선행성 부족, 기존 변수와의 중복, 국면 변화로 모인다.</div>
<h3>분야별 한 줄 요약</h3>{ATT_CATS}
<h3>중간발표 이후 (11/04 ~ 12/04) — 날짜순</h3>
<p class="cap">평가 조건이 행마다 다르다(11/07 결과는 평가 2019.12~, F_v3~F_v6는 2021.01~). 숫자는 같은 행 안의 '전 → 후'로만 읽는다. 출처: History 각 README, final-model-v4 docs, 팀 해설(11/07).</p>
{ATT_AFTER}
<h3>중간발표 전 (9월 ~ 10/20)</h3>
<p class="cap">v4~v12는 연 1회·분기 재학습, 시도와 서울 25개 구 패널로 진행(평가 2018~2025). 출처: 원폴더 2-1. 중간발표_모델실험기록_v1-v19, 중간발표 README.</p>
{ATT_BEFORE}
<h3>계획했지만 하지 않은 것</h3>{ATT_NOT}
<p class="cap">확인하지 못한 것: 미국 30개 도시 결과표. 네이버 검색량은 12/06 팀원이 원자료(데이터랩 엑셀·정리 CSV, 팀 저장소 experiment_KS)를 올려 S09로 다시 돌렸다(팀원 변환값과 같음을 확인).</p>
</section>

<section>
<h2>부록. 전체 성적표 — 모든 실험 × 모든 모형 × 모든 지표</h2>
<p class="cap">↓ = 작을수록 좋음. 칸 안 작은 숫자 = 기준(노랑)과 같은 모형끼리의 차이. 엑셀판: <code>out\\03_서브실험_성적표.xlsx</code> (기간별 시트 포함).</p>
{full_table(S, '변화율')}{full_table(S, '급등')}{full_table(S, '급락')}
</section>
<script>function go(i){{document.querySelectorAll('section').forEach((s,k)=>s.classList.toggle('on',k==i));document.querySelectorAll('nav button').forEach((b,k)=>b.classList.toggle('on',k==i));window.scrollTo(0,0)}}</script>
</body></html>"""
f = os.path.join(EXP, "out", "F_v6_시도와_원인분석.html")
open(f, "w", encoding="utf-8").write(html)
print("저장:", f, round(len(html) / 1e6, 1), "MB")
