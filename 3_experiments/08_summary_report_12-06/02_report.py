"""중간발표 이후 시도와 원인 분석 — 최종 정리 (F_v6·F_v7 종합, 2026-12-06) HTML 한 파일.
입력: out/rescore*.csv (01_rescore.py), F_v6·F_v7 out/ 결과표, F_v6 옛 보고서(시도 목록 표).
출력: ../F_v6-v7_시도와_원인분석_최종정리_12-06.html
"""
import base64
import html
import json
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
H = os.path.dirname(HERE)
V6 = os.path.join(H, "06_F_v6_sub_experiments_12-04")
V7 = os.path.join(H, "07_F_v7_professor_feedback_12-04")
O7 = os.path.join(V7, "out")
RES = os.path.join(HERE, "out")
DST = os.path.join(RES, "F_v6-v7_시도와_원인분석_최종정리_12-06.html")


def rd(p):
    return pd.read_csv(p, encoding="utf-8-sig")


E = html.escape
S = rd(os.path.join(RES, "rescore.csv")).set_index("코드")
B = rd(os.path.join(RES, "rescore_boot.csv"))
BJ = {(r.코드, r.지표): r for r in B.itertuples()}
MET = ["변화율 오차 (앙상블3)", "급등 PR-AUC", "급등 F1", "급등 BSS", "급락 PR-AUC", "급락 F1", "급락 BSS"]
MSHORT = {"변화율 오차 (앙상블3)": "변화율 오차", "급등 PR-AUC": "급등 PR-AUC", "급등 F1": "급등 F1", "급등 BSS": "급등 BSS",
          "급락 PR-AUC": "급락 PR-AUC", "급락 F1": "급락 F1", "급락 BSS": "급락 BSS"}

C_GOOD, C_BAD, C_NS = "#257de0", "#f47230", "#a3a3a3"
SHORT = {"S01": "실거래 X", "S02": "− 중간 정책", "S03": "정책 교체", "S04": "+ 새 정책", "S05": "심리 지역차", "S06": "규제지역", "S07": "역전세",
         "S08": "유튜브", "S09": "네이버 검색량", "S10": "팀 최종 ①", "S11": "새 변수 전부", "S12": "① + 심리", "S13": "47 → 32개", "S14": "① → 32개", "S15": "① + 심리, 32개",
         "R18": "32 + 심리 + 정책", "R19": "★ 최종 (32 + 심리)", "R24": "최종 + 네이버", "R21": "실거래 X 계절조정", "R22": "실거래 X 계절+3개월", "R23": "실거래 X 12개월"}


# ---------- 표 조각 ----------
def sigcell(code, m, digits=3):
    v = S.loc[code, m]
    if code in ("R00", "AR"):
        cls = "base" if code == "R00" else ""
        return f"<td class='{cls}'>{v:.{digits}f}</td>"
    r = BJ[(code, m)]
    cls = {"유의한 개선": "good", "유의한 악화": "bad"}.get(r.판정, "ns")
    tip = f"중간발표 대비 {r.차이:+.3f}, 95% 구간 [{r.하한:+.3f}, {r.상한:+.3f}] → {r.판정}"
    return f"<td class='{cls}' title='{E(tip)}'>{v:.{digits}f}<span class='d'>{r.차이:+.3f}</span></td>"


def table(df, cols=None, cls="", fmt=None, idx=False):
    cols = cols or list(df.columns)
    h = f"<table class='{cls}'><tr>" + ("<th></th>" if idx else "") + "".join(f"<th>{E(str(c))}</th>" for c in cols) + "</tr>"
    for i, r in df.iterrows():
        h += "<tr>" + (f"<td class='l'>{E(str(i))}</td>" if idx else "")
        for c in cols:
            v = r[c]
            if fmt and c in fmt and isinstance(v, (int, float, np.floating)) and not pd.isna(v):
                v = fmt[c](v)
            elif isinstance(v, (float, np.floating)):
                v = "" if pd.isna(v) else f"{v:.3f}"
            h += f"<td>{v}</td>" if isinstance(v, str) and v.startswith("<") else f"<td>{E(str(v))}</td>"
        h += "</tr>"
    return h + "</table>"


# ---------- 그림 1: 중간발표 대비 차이 (점 + 95% 구간) ----------
def forest(codes):
    panels = [("변화율 오차 (앙상블3)", "변화율 오차 줄어듦", -1), ("급등 PR-AUC", "급등 PR-AUC", 1), ("급락 PR-AUC", "급락 PR-AUC", 1)]
    rowh, top, left, pw, gap = 22, 46, 210, 180, 18
    W = left + len(panels) * (pw + gap)
    Hh = top + rowh * len(codes) + 30
    s = [f"<svg viewBox='0 0 {W} {Hh}' class='chart' role='img' aria-label='중간발표 대비 차이와 95% 구간'>"]
    for i, c in enumerate(codes):
        y = top + i * rowh + rowh / 2
        if i % 2 == 0:
            s.append(f"<rect x='0' y='{top + i * rowh}' width='{W}' height='{rowh}' fill='#f6f6f4'/>")
        star = "font-weight:700;" if c == "R19" else ""
        s.append(f"<text x='{left - 10}' y='{y + 4}' text-anchor='end' class='lab' style='{star}'>{E(c)} {E(SHORT.get(c, S.loc[c, '이름']))}</text>")
    for j, (m, title, sign) in enumerate(panels):
        x0 = left + j * (pw + gap)
        vals = []
        for c in codes:
            r = BJ[(c, m)]
            vals += [sign * r.하한, sign * r.상한]
        lim = max(abs(min(vals)), abs(max(vals))) * 1.05
        sx = lambda v: x0 + pw / 2 + v / lim * (pw / 2)
        s.append(f"<text x='{x0 + pw / 2}' y='16' text-anchor='middle' class='pt'>{E(title)}</text>")
        s.append(f"<text x='{x0 + 4}' y='34' class='ax'>← 나빠짐</text><text x='{x0 + pw - 4}' y='34' text-anchor='end' class='ax'>좋아짐 →</text>")
        s.append(f"<line x1='{sx(0)}' x2='{sx(0)}' y1='{top - 4}' y2='{top + rowh * len(codes)}' stroke='#555' stroke-width='1'/>")
        for t in (-lim * 0.5, lim * 0.5):
            s.append(f"<line x1='{sx(t)}' x2='{sx(t)}' y1='{top}' y2='{top + rowh * len(codes)}' stroke='#e2e2e2' stroke-width='1'/>")
            s.append(f"<text x='{sx(t)}' y='{top + rowh * len(codes) + 14}' text-anchor='middle' class='ax'>{t:+.2f}</text>")
        for i, c in enumerate(codes):
            r = BJ[(c, m)]
            y = top + i * rowh + rowh / 2
            col = {"유의한 개선": C_GOOD, "유의한 악화": C_BAD}.get(r.판정, C_NS)
            lo, hi = sorted([sign * r.하한, sign * r.상한])
            tip = f"{c} {m}: 중간발표 대비 {r.차이:+.3f} [{r.하한:+.3f}, {r.상한:+.3f}] {r.판정}"
            s.append(f"<g><title>{E(tip)}</title><rect x='{x0}' y='{y - rowh / 2}' width='{pw}' height='{rowh}' fill='transparent'/>"
                     f"<line x1='{sx(lo)}' x2='{sx(hi)}' y1='{y}' y2='{y}' stroke='{col}' stroke-width='2' stroke-linecap='round'/>"
                     f"<circle cx='{sx(sign * r.차이)}' cy='{y}' r='4.5' fill='{col}' stroke='#fff' stroke-width='2'/></g>")
    s.append("</svg>")
    return "".join(s)


# ---------- 그림 2: 실거래 Y 다듬기 — 선행 vs 단순 모형 대비 개선 ----------
def ytrade(df):
    W, Hh, l, r_, t, b = 760, 360, 70, 230, 24, 46
    xs, ys = (-2.5, 3.5), (-2.5, 17.5)
    sx = lambda v: l + (v - xs[0]) / (xs[1] - xs[0]) * (W - l - r_)
    sy = lambda v: Hh - b - (v - ys[0]) / (ys[1] - ys[0]) * (Hh - t - b)
    s = [f"<svg viewBox='0 0 {W} {Hh}' class='chart' role='img' aria-label='실거래 Y 다듬기: 선행 개월과 단순 모형 대비 개선'>"]
    for v in range(0, 18, 5):
        s.append(f"<line x1='{l}' x2='{W - r_}' y1='{sy(v)}' y2='{sy(v)}' stroke='#e6e6e6'/><text x='{l - 8}' y='{sy(v) + 4}' text-anchor='end' class='ax'>{v}%</text>")
    for v in range(-2, 4):
        s.append(f"<text x='{sx(v)}' y='{Hh - b + 16}' text-anchor='middle' class='ax'>{v:+d}</text>")
    s.append(f"<line x1='{l}' x2='{W - r_}' y1='{sy(0)}' y2='{sy(0)}' stroke='#888'/>")
    s.append(f"<text x='{(l + W - r_) / 2}' y='{Hh - 8}' text-anchor='middle' class='ax'>R-ONE보다 몇 개월 먼저 움직이나 (+ = 먼저, − = 늦게)</text>")
    s.append(f"<text x='14' y='{(t + Hh - b) / 2}' text-anchor='middle' class='ax' transform='rotate(-90 14 {(t + Hh - b) / 2})'>단순 모형 대비 오차 개선</text>")
    ref = 15.35
    s.append(f"<line x1='{l}' x2='{W - r_}' y1='{sy(ref)}' y2='{sy(ref)}' stroke='{C_GOOD}' stroke-dasharray='5 4' stroke-width='2'/>"
             f"<text x='{W - r_ + 6}' y='{sy(ref) + 4}' class='lab' fill='#191919'>R-ONE을 Y로 (15.4%)</text>")
    df = df.assign(lead=df["lead"].astype(int)).sort_values(["lead", "imp"])
    placed = {}
    for rr in df.itertuples():
        x, y = sx(rr.lead), sy(rr.imp)
        ly = y
        for py in placed.get(rr.lead, []):
            if abs(ly - py) < 13:
                ly = py - 13
        placed.setdefault(rr.lead, []).append(ly)
        tip = f"{rr.code} {rr.name}: 선행 {rr.lead:+d}개월, 단순 모형 대비 {rr.imp:.1f}%, 급락 PR-AUC {rr.pr:.3f}"
        s.append(f"<g><title>{E(tip)}</title><circle cx='{x}' cy='{y}' r='5' fill='#6a4ce2' stroke='#fff' stroke-width='2'/>"
                 f"<text x='{x + 9}' y='{ly + 4}' class='lab'>{E(rr.code)}</text></g>")
    s.append("</svg>")
    return "".join(s)


# ---------- 그림 3·4: 전국 흐름 (최종 모델) ----------
def flow(d):
    d = d.sort_values("t").reset_index(drop=True)
    n = len(d)
    W, l, r_, t, b = 980, 50, 150, 14, 34
    reg = [("2021-01", "2022-06", "상승기", "#fbeee2"), ("2022-07", "2023-06", "하락기", "#e3ebf7"), ("2023-07", "2026-02", "재상승기", "#e6f1e8")]
    idx = {v: i for i, v in enumerate(d.t)}

    def frame(Hh, ys, series, label_fmt, yticks, aria):
        sx = lambda i: l + i / (n - 1) * (W - l - r_)
        sy = lambda v: Hh - b - (v - ys[0]) / (ys[1] - ys[0]) * (Hh - t - b)
        s = [f"<svg viewBox='0 0 {W} {Hh}' class='chart' role='img' aria-label='{E(aria)}'>"]
        for a, z, nm, col in reg:
            s.append(f"<rect x='{sx(idx[a]) - 4}' y='{t}' width='{sx(idx[z]) - sx(idx[a]) + 8}' height='{Hh - t - b}' fill='{col}'/>"
                     f"<text x='{sx(idx[a]) + 2}' y='{t + 12}' class='ax'>{nm}</text>")
        for v in yticks:
            s.append(f"<line x1='{l}' x2='{W - r_}' y1='{sy(v)}' y2='{sy(v)}' stroke='#ffffff' stroke-width='1'/><text x='{l - 6}' y='{sy(v) + 4}' text-anchor='end' class='ax'>{label_fmt(v)}</text>")
        if ys[0] < 0 < ys[1]:
            s.append(f"<line x1='{l}' x2='{W - r_}' y1='{sy(0)}' y2='{sy(0)}' stroke='#666'/>")
        for yy in range(2021, 2027):
            k = f"{yy}-01"
            if k in idx:
                s.append(f"<text x='{sx(idx[k])}' y='{Hh - b + 16}' text-anchor='middle' class='ax'>{yy}</text>")
        ends = sorted(((sy(d[c_].iloc[-1]), nm) for c_, nm, _, _ in series), reverse=True)
        lab_y, prev = {}, None
        for yv, nm in ends:            # 아래에서 위로, 13px 이상 띄움
            yv = min(yv, prev - 13) if prev is not None else yv
            lab_y[nm] = prev = yv
        for col_, nm, colr, dash in series:
            pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(d[col_]))
            s.append(f"<polyline points='{pts}' fill='none' stroke='{colr}' stroke-width='2' {('stroke-dasharray=' + chr(39) + dash + chr(39)) if dash else ''}/>")
            s.append(f"<text x='{W - r_ + 8}' y='{lab_y[nm] + 4}' class='lab'>{E(nm)}</text>")
        for i, rr in d.iterrows():
            tip = f"{rr.t} · " + " · ".join(f"{nm} {label_fmt(rr[c])}" for c, nm, _, _ in series)
            s.append(f"<rect x='{sx(i) - (W - l - r_) / (2 * n)}' y='{t}' width='{(W - l - r_) / n}' height='{Hh - t - b}' fill='transparent'><title>{E(tip)}</title></rect>")
        s.append("</svg>")
        return "".join(s)

    a = frame(300, (-1.6, 3.0), [("y", "실제", "#191919", ""), ("E3", "최종 예측 (앙상블3)", C_GOOD, ""), ("AR", "단순 모형(AR)", "#9a9a9a", "5 4")],
              lambda v: f"{v:+.1f}%", [-1, 0, 1, 2, 3], "6개월 뒤 변화율, 17개 시·도 평균")
    bb = frame(240, (0, 0.6), [("dn", "실제 급락 비율", "#191919", "2 3"), ("Pdn", "급락 확률 (XGB)", C_BAD, "")],
               lambda v: f"{v * 100:.0f}%", [0, 0.2, 0.4, 0.6], "급락 확률 평균과 실제 급락 비율")
    return a, bb


def img64(p):
    return "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()


# ================= 자료 =================
# 실거래 Y 다듬기
K = rd(os.path.join(O7, "04_핵심지표.csv"))
LD = rd(os.path.join(O7, "11_선행성.csv"))
YD = rd(os.path.join(O7, "03_Y진단.csv"))
K["code"] = K["실험"].str.split().str[0]
LD["code"] = LD["지수"].str.split().str[0]
YD["code"] = YD["Y"].str.split().str[0]
ycodes = ["Y10", "Y11", "Y12", "Y13", "Y14", "Y16", "Y20", "Y21", "Y22", "Y23", "Y24", "Y25", "Y26", "Y27"]
YN = {"Y10": "원지수 (다듬지 않음)", "Y11": "STL 계절조정", "Y12": "달 평균 계절조정", "Y13": "STL 계절조정 + 3개월 평균", "Y14": "상태공간 (추세 + 계절)",
      "Y16": "목표만 양쪽 STL 추세", "Y20": "원지수 3개월 평균", "Y21": "원지수 6개월 평균", "Y22": "원지수 12개월 평균", "Y23": "STL 계절조정 + 2개월 평균",
      "Y24": "STL 계절조정 + 6개월 평균", "Y25": "STL 계절조정 + 지수평활", "Y26": "STL 계절조정 + HP 필터", "Y27": "STL 계절조정 + 칼만 로컬 레벨"}
yrows = []
for c in ["R00"] + ycodes:
    k = K[K.code == c].iloc[0]
    ld = LD[LD.code == c]
    yd = YD[YD.code == c] if c != "R00" else YD[YD.Y.str.startswith("R-ONE")]
    yrows.append({"code": c, "name": "R-ONE 월세지수 (최종 Y)" if c == "R00" else YN[c],
                  "imp": k["변화율 E3 적응가중 AR 대비 개선율"] * 100, "uproc": k["급등 E1 트리평균 ROC-AUC"], "dnroc": k["급락 XGB ROC-AUC"],
                  "pr": k["급락 XGB PR-AUC"], "lead": int(ld["가장 잘 맞는 선행(개월)"].iloc[0]) if len(ld) else None,
                  "ac": yd["월 변화 자기상관"].iloc[0], "corr": yd["R-ONE과 상관(같은 6개월)"].iloc[0]})
YT = pd.DataFrame(yrows)

# 예측 기간
HZ = rd(os.path.join(O7, "13_예측기간비교.csv"))
HZ = HZ[HZ["모형"] != "최종 + 심리, 32개 (실거래 X 포함)"].copy()
HZ["모형"] = HZ["모형"].replace({"기준 + 심리, 32개 (실거래 X 없음)": "최종 모델", "중간발표 기준": "중간발표 입력"})

# 국면
PH = rd(os.path.join(O7, "05_국면별.csv"))
FL = rd(os.path.join(O7, "05_전국흐름.csv"))
fl = FL[FL["모형"].str.contains("R19")].groupby("t")[["y", "E3", "AR", "Pdn", "dn"]].mean().reset_index()
RG = rd(os.path.join(O7, "05_시도별.csv"))

# 정책
PC = rd(os.path.join(O7, "03_정책x매매월세_상관.csv"))
PB = rd(os.path.join(O7, "08_정책효과_부트스트랩.csv"))

# 동인 단위 Shapley
SH = rd(os.path.join(O7, "16_동인몫.csv")).replace("지역 표시", "지역 더미")
SP = rd(os.path.join(O7, "16_동인_국면별.csv")).replace("지역 표시", "지역 더미")
SL = rd(os.path.join(O7, "16_동인Shapley_long.csv"))

# 옛 보고서의 시도 목록 표
old = open(os.path.join(V6, "out", "F_v6_시도와_원인분석.html"), encoding="utf-8").read()


def old_table(after):
    i = old.index(after)
    j = old.index("<table", i)
    k = old.index("</table>", j)
    rows = []
    for tr in re.findall(r"<tr.*?</tr>", old[j:k], flags=re.S):
        cells = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, flags=re.S)]
        rows.append([re.sub(r"\s*\(\d쪽\)|\s*\(\d~\d쪽\)", "", x).replace("(이 보고서 1~4쪽)", "(F_v6)").replace("(재현함 ↓)", "") for x in cells])
    return rows


T_AFTER = old_table("중간발표 이후 (11/04 ~ 12/04)")
T_BEFORE = old_table("중간발표 전 (9월 ~ 10/20)")
T_NOT = old_table("계획했지만 하지 않은 것")
for r in T_AFTER:   # 같은 평가 기간 부트스트랩으로 다시 보니 실거래 X 단독은 유의하지 않음
    if r[:2] == ["12/04", "서브 실험"]:
        r[3] = "난수 재실행 기준으로는 실거래 X·심리 지역차가 급락 개선. 같은 기간 블록 부트스트랩으로 다시 보면 심리 지역차(F1)·그 조합만 유의 (2장)"

NEW = [
    ["12/04", "방향", "교수님 면담 의견: 실거래 지수로 R-ONE을 맞히면 자기모순, Y는 하나만, 실거래는 계절조정해 Y로 다시, 국면별 정리, 정책 × 매매", "—", "방향 전환", "실거래 X는 참고용으로 낮춤"],
    ["12/04", "실거래 Y", "실거래 지수를 계절조정·평활해 Y로 13가지 (STL·달 평균·상태공간·양쪽 추세·2·3·6·12개월 평균·지수평활·HP·칼만)", "최고 Y13: 단순 모형 대비 11.4% (R-ONE 15.4%), 급락 PR-AUC 0.316 (R-ONE 0.681)", "실패 (보조 지표)", "다듬을수록 자기 흐름만 맞히고 R-ONE보다 늦어짐"],
    ["12/04", "실거래 X", "다듬은 실거래 지수를 X로 (계절조정·3개월 평균·12개월 평균)", "급락 PR-AUC 0.659~0.675 (원지수 0.701, 중간발표 0.681)", "효과 없음", "실거래 X의 가치인 3개월 선행이 사라짐"],
    ["12/04", "모형", "실거래 X를 뺀 주 모형: 32개 + 심리 지역차", "급락 PR-AUC 0.681 → 0.754, F1 0.573 → 0.660", "채택 (최종 모델)", "실거래 X 없이도 심리 지역차·32개 정리로 경보 개선 유지"],
    ["12/04", "정책", "최종 모델 + 새 정책지수 3열", "급락 PR-AUC 0.758, F1 0.654, 변화율 오차 0.665 (최종 0.661)", "효과 없음", "정책지수의 78~88%를 기존 변수가 이미 설명"],
    ["12/04", "기간", "예측 기간 3·6·12개월 비교", "3개월은 단순 모형으로 충분, 12개월은 단순 모형을 못 넘음", "6개월 유지", "—"],
    ["12/04", "정책", "정책지수 × 매매지수", "매매 급등 Brier −3.6% (유의), 월세는 차이 없음", "참고", "정책은 월세보다 매매와 함께 움직임"],
    ["12/04", "설명", "변수 단위 롤링 TreeSHAP", "기준금리 순위 급등 43위·급락 17위", "참고", "⑥은 '금리'보다 통화·대출"],
    ["12/04", "설명", "동인 단위 Shapley (6개 동인 + 월세 자체 흐름 + 지역 더미, 256개 조합)", "경제 동인 몫: 변화율 48% · 급등 52% · 급락 72%", "채택 (발표)", "닮은 변수끼리 몫을 나눠 갖는 문제가 없음"],
    ["12/04", "검증", "독립 검증: SHAP 학습 행 순서·반올림", "평가한 모형과 예측 차 최대 2.6e-05", "수정", "—"],
    ["12/05", "검증", "최종 − 중간발표 블록 부트스트랩 (급등 포함)", "급락 PR-AUC +0.073 [+0.024, +0.127], 급락 F1 +0.087, 급락 BSS +0.081", "근거", "급등·변화율은 유의하지 않음"],
    ["12/05", "Y 정의", "사건 기준 다시 보기 (분위수·±1.5·±2.0%·경로)", "분위수·±1.5·±2.0 실패, 경로는 결과 거의 같음", "±1% 끝점 유지", "중간발표와 같은 기준"],
    ["12/06", "정리", "최종 모델 코드를 한 폴더로 (입력표 포함, 다른 폴더 안 읽음)", "처음부터 다시 돌려 기록과 차이 0", "완료", "깃허브·웹 적용 준비"],
]
T_AFTER = T_AFTER[:1] + T_AFTER[1:] + NEW


def list_table(rows, judge_col=None):
    h = "<table class='list'><tr>" + "".join(f"<th>{E(c)}</th>" for c in rows[0]) + "</tr>"
    for r in rows[1:]:
        h += "<tr>"
        for k, c in enumerate(r):
            cls = ""
            if judge_col is not None and k == judge_col:
                cls = "j-ok" if c.startswith("채택") else ("j-no" if any(w in c for w in ("실패", "효과 없음", "악화", "폐기")) else "j-mid")
            h += f"<td class='{cls}'>{E(c)}</td>"
        h += "</tr>"
    return h + "</table>"


jc = T_AFTER[0].index("판정")
n_all = len(T_AFTER) - 1
n_ok = sum(r[jc].startswith("채택") for r in T_AFTER[1:])
n_no = sum(any(w in r[jc] for w in ("실패", "효과 없음", "악화", "폐기")) for r in T_AFTER[1:])

# ================= 본문 =================
order = ["S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S09", "S10", "S11", "S12", "S13", "S14", "S15", "S16", "S17", "R18", "R19", "R24", "R21", "R22", "R23"]


def exp_table():
    h = "<table class='exp'><tr><th>실험</th>" + "".join(f"<th>{E(MSHORT[m])}</th>" for m in MET) + "</tr>"
    last = None
    for c in ["AR", "R00"] + order:
        r = S.loc[c]
        if r.묶음 != last:
            h += f"<tr class='grp'><td colspan='{len(MET) + 1}'>{E(r.묶음)}</td></tr>"
            last = r.묶음
        star = " class='final'" if c == "R19" else (" class='baseRow'" if c == "R00" else "")
        h += f"<tr{star}><td class='l nm'><b>{E(c)}</b> {E(r.이름)}</td>" + "".join(sigcell(c, m) for m in MET) + "</tr>"
    return h + "</table>"


# 최종 성적표 (모델별, 최종 모델)
def per_model():
    import sys
    sys.path.insert(0, HERE)
    import importlib.util
    spec = importlib.util.spec_from_file_location("rs", os.path.join(HERE, "01_rescore.py"))
    src = open(os.path.join(HERE, "01_rescore.py"), encoding="utf-8").read().split("D = {k: load")[0]
    ns = {"__file__": os.path.join(HERE, "01_rescore.py")}
    exec(compile(src, "rs", "exec"), ns)
    d = ns["load"](os.path.join(V7, "analysis", "output"), "R19_Y월세RONE_X기준+심리_32개")
    e = pd.read_csv(os.path.join(V7, "analysis", "output", "앙상블_R19_Y월세RONE_X기준+심리_32개_from202101_to202602", "앙상블예측_h6_W4.csv"), encoding="utf-8-sig")
    e = e[(e.t >= "2021-01") & (e.t <= "2026-02")]
    from sklearn.metrics import average_precision_score, f1_score
    rows = []
    for m, lab, em, cm in [("AR(Ridge)", "단순 모형(AR)", "AR(Ridge)", "AR(Logit)"), ("RF", "RF", "RF", "RF"), ("ET", "ET", "ET", "ET"), ("XGB", "XGB", "XGB", "XGB"),
                           ("E1", "앙상블1", "E1_트리동일가중", "E1"), ("E2", "앙상블2", "E2_트리+추세", None), ("E3", "앙상블3", "E3_적응가중", None)]:
        r = {"모델": lab, "변화율 오차": (e.y - e[em]).abs().mean(), "방향 적중": f"{(np.sign(e[em]) == np.sign(e.y)).mean() * 100:.1f}%"}
        for task, ko in (("up", "급등"), ("dn", "급락")):
            if cm is None:
                r[ko + " PR-AUC"] = r[ko + " F1"] = r[ko + " BSS"] = "—"
                continue
            c = d[task]
            y = c.y.astype(int).values
            p = c[cm].values
            r[ko + " PR-AUC"] = average_precision_score(y, p)
            r[ko + " F1"] = f1_score(y, (p >= c.clim.values).astype(int), zero_division=0)
            r[ko + " BSS"] = 1 - np.mean((p - y) ** 2) / np.mean((c.clim.values - y) ** 2)
        rows.append(r)
    T = pd.DataFrame(rows)
    pick = {("변화율 오차", "앙상블3"), ("급등 PR-AUC", "앙상블1"), ("급등 F1", "앙상블1"), ("급등 BSS", "앙상블1"),
            ("급락 PR-AUC", "XGB"), ("급락 F1", "XGB"), ("급락 BSS", "XGB")}
    h = "<table><tr>" + "".join(f"<th>{c}</th>" for c in T.columns) + "</tr>"
    for _, r in T.iterrows():
        h += "<tr>" + "".join(
            f"<td class='{'pick' if (c, r.모델) in pick else ('l' if c == '모델' else '')}'>{(f'{v:.3f}' if isinstance(v, float) else E(str(v)))}</td>" for c, v in r.items()) + "</tr>"
    return h + "</table>"


# 국면 표
def phase_table():
    pick = {"단순 모형(AR)": None, "중간발표 입력": "R00", "최종 모델": "R19"}
    rows = []
    for ph in ["상승기 21.01~22.06", "하락기 22.07~23.06", "재상승기 23.07~26.02", "전체 21.01~26.02"]:
        q = PH[PH.국면 == ph]
        r19 = q[q.모형.str.contains("R19")].iloc[0]
        r00 = q[q.모형.str.contains("R00")].iloc[0]
        rows.append({"국면": ph, "평가 수": int(r19.N), "변화율 오차 단순 모형": r19["MAE AR"], "중간발표": r00["MAE E3"], "최종": r19["MAE E3"],
                     "급락 사건": int(r19["급락 사건 수"]), "급락 PR-AUC 무작위": r19["급락 기준율"], "급락 PR-AUC 중간발표": r00["급락 PR-AUC"], "급락 PR-AUC 최종": r19["급락 PR-AUC"],
                     "급등 사건": int(r19["급등 사건 수"]), "급등 PR-AUC 최종": r19["급등 PR-AUC"]})
    return table(pd.DataFrame(rows))


def region_table():
    r19 = RG[RG.모형.str.contains("R19")].set_index("시도")
    r00 = RG[RG.모형.str.contains("R00")].set_index("시도")
    T = pd.DataFrame({"변화율 오차 단순 모형": r19["MAE AR"], "중간발표": r00["MAE E3"], "최종": r19["MAE E3"],
                      "최종의 단순 모형 대비 개선": (r19["AR 대비 개선율 E3"] * 100).map(lambda v: f"{v:+.0f}%"),
                      "급락 사건": r19["급락 사건 수"].astype(int), "급락 PR-AUC 중간발표": r00["급락 PR-AUC"], "급락 PR-AUC 최종": r19["급락 PR-AUC"]})
    T = T.sort_values("최종의 단순 모형 대비 개선", key=lambda s: s.str.rstrip("%").astype(float))
    return table(T, idx=True)


def shap_tables():
    sh = SH.iloc[2:].copy()
    sh.columns = ["동인", "전체 급등", "전체 급락", "전체 변화율", "경제 급등", "경제 급락", "경제 변화율"]
    for c in sh.columns[1:]:
        sh[c] = pd.to_numeric(sh[c])
    sh = sh.set_index("동인")
    t1 = pd.DataFrame({"변화율": sh["경제 변화율"], "급등": sh["경제 급등"], "급락": sh["경제 급락"]}).dropna()
    t1.loc["(전체 예측 중 경제 동인 5개 몫)"] = [sh.loc[t1.index[:5], "전체 변화율"].sum(), sh.loc[t1.index[:5], "전체 급등"].sum(), sh.loc[t1.index[:5], "전체 급락"].sum()]
    t1x = pd.DataFrame({"변화율": sh["전체 변화율"], "급등": sh["전체 급등"], "급락": sh["전체 급락"]}).loc[["③ 매매·전세 가격", "월세 자체 흐름", "지역 더미"]]
    f1 = {c: (lambda v: f"{v:.0f}%") for c in ["변화율", "급등", "급락"]}
    # 국면별 %p (급등·급락)
    sp = SP[SP.과제.isin(["급등", "급락"])].pivot_table(index="동인", columns=["과제", "국면"], values="평균 기여(%p, +면 올림)")
    order_d = ["① 임차수요", "② 주택공급", "④ 임대시장 수급", "⑤ 시장심리", "⑥ 금리·대출·거시", "③ 매매·전세 가격", "월세 자체 흐름", "지역 더미"]
    sp = sp.reindex(order_d)
    phs = ["상승기 21.01~22.06", "하락기 22.07~23.06", "재상승기 23.07~26.02"]
    h = "<table><tr><th rowspan='2'>동인</th><th colspan='3'>급등 확률에 (%p)</th><th colspan='3'>급락 확률에 (%p)</th></tr><tr>" + \
        "".join(f"<th>{p.split()[0]}</th>" for p in phs) * 2 + "</tr>"
    for dn in order_d:
        h += f"<tr><td class='l'>{E(dn)}</td>"
        for task in ("급등", "급락"):
            for p in phs:
                v = sp.loc[dn, (task, p)]
                cls = "up" if v >= 1 else ("down" if v <= -1 else "")
                h += f"<td class='{cls}'>{(f'{v:+.1f}' if abs(v) >= 0.05 else '0.0')}</td>"
        h += "</tr>"
    # 합계: 기준값 + 기여 합 = 평균 확률 (효율성)
    L = SL.copy()
    L["ph"] = np.select([L.t <= "2022-06", L.t <= "2023-06"], phs[:2], phs[2])
    g = L.groupby(["과제", "ph", "t", "region"]).agg(base=("기준값", "first"), s=("phi", "sum"), pred=("예측", "first"), y=("y", "first")).reset_index()
    g["ev"] = np.where(g.과제 == "급등", g.y >= 1, g.y <= -1)
    tot = []
    for task in ("급등", "급락"):
        for p in phs:
            q = g[(g.과제 == task) & (g.ph == p)]
            tot.append([task, p, q.base.mean(), q.s.mean(), q.base.mean() + q.s.mean(), q.pred.mean(), q.ev.mean() * 100])
    T = pd.DataFrame(tot, columns=["과제", "국면", "기준값(출발점)", "+ 8개 기여 합", "= 평균 확률", "(검산: 실제 예측 평균)", "실제 사건 비율"])
    T["+ 8개 기여 합"] = T["+ 8개 기여 합"].map(lambda v: f"{v:+.1f}")
    h += "</table>"
    return table(t1, fmt=f1, idx=True), table(t1x, fmt=f1, idx=True), h, table(T, fmt={c: (lambda v: f"{v:.1f}") for c in ["기준값(출발점)", "= 평균 확률", "(검산: 실제 예측 평균)", "실제 사건 비율"]})


def down_months():
    L = SL[(SL.t >= "2022-07") & (SL.t <= "2023-02")]
    g = L.groupby(["과제", "t", "region"]).agg(pred=("예측", "first"), y=("y", "first")).reset_index()
    rows = []
    for t in sorted(g.t.unique()):
        u = g[(g.과제 == "급등") & (g.t == t)]
        dd = g[(g.과제 == "급락") & (g.t == t)]
        rows.append({"결정월": t, "급등 확률 평균": u.pred.mean(), "실제 급등 비율": (u.y >= 1).mean() * 100,
                     "급락 확률 평균": dd.pred.mean(), "실제 급락 비율": (dd.y <= -1).mean() * 100})
    return table(pd.DataFrame(rows), fmt={c: (lambda v: f"{v:.1f}%") for c in ["급등 확률 평균", "실제 급등 비율", "급락 확률 평균", "실제 급락 비율"]})


def ytable():
    h = "<table><tr><th>Y</th><th>다듬는 법</th><th>단순 모형 대비 오차 개선</th><th>급등 ROC</th><th>급락 ROC</th><th>급락 PR-AUC (무작위 0.09)</th><th>R-ONE보다 먼저 (개월)</th><th>월 변화 자기상관</th><th>R-ONE과 상관</th></tr>"
    for r in YT.itertuples():
        cls = " class='baseRow'" if r.code == "R00" else (" class='hl'" if r.code == "Y13" else "")
        lead = "—" if r.lead is None or pd.isna(r.lead) else f"{int(r.lead):+d}"
        h += f"<tr{cls}><td class='l'><b>{r.code if r.code != 'R00' else 'R-ONE'}</b></td><td class='l'>{E(r.name)}</td><td>{r.imp:.1f}%</td><td>{r.uproc:.3f}</td><td>{r.dnroc:.3f}</td><td>{r.pr:.3f}</td><td>{lead}</td><td>{r.ac:.2f}</td><td>{r.corr:.2f}</td></tr>"
    return h + "</table>"


def xtable():
    h = "<table class='exp'><tr><th>실험</th>" + "".join(f"<th>{E(MSHORT[m])}</th>" for m in MET) + "</tr>"
    for c in ["R00", "S01", "R21", "R22", "R23"]:
        h += f"<tr{' class=baseRow' if c == 'R00' else ''}><td class='l'><b>{c}</b> {E(S.loc[c, '이름'])}</td>" + "".join(sigcell(c, m) for m in MET) + "</tr>"
    return h + "</table>"


def horizon_table():
    T = HZ[["예측 기간", "모형", "MAE E3", "AR 대비 개선 E3", "급등 ROC-AUC", "급등 PR-AUC", "급등 기준율", "급락 ROC-AUC", "급락 PR-AUC", "급락 기준율", "급락 F1"]].copy()
    T.columns = ["예측 기간", "입력", "변화율 오차", "단순 모형 대비 개선", "급등 ROC", "급등 PR-AUC", "급등 무작위", "급락 ROC", "급락 PR-AUC", "급락 무작위", "급락 F1"]
    return table(T, fmt={"단순 모형 대비 개선": lambda v: f"{v * 100:+.1f}%"})


def policy_tables():
    pc = PC.pivot_table(index="정책", columns=["기간", "Y"], values="상관(전국 평균)")
    pc = pc[[("학습기 16.07~20.12", "월세"), ("학습기 16.07~20.12", "매매"), ("평가기 21.01~26.02", "월세"), ("평가기 21.01~26.02", "매매"), ("전체 16.07~26.02", "월세"), ("전체 16.07~26.02", "매매")]]
    pc.columns = ["16.07~20.12 월세", "16.07~20.12 매매", "21.01~26.02 월세", "21.01~26.02 매매", "전체 월세", "전체 매매"]
    pb = PB.copy()
    pb["구간"] = pb.apply(lambda r: f"[{r['95% 구간 아래']:+.4f}, {r['95% 구간 위']:+.4f}]", axis=1)
    pb["지표"] = pb["지표"].replace({"MAE E3": "변화율 오차 (앙상블3)", "MAE ET": "변화율 오차 (ET)", "MAE E2": "변화율 오차 (앙상블2)",
                                    "Brier dn Pdn": "급락 Brier", "Brier up Pup": "급등 Brier"})
    pb = pb[["Y", "지표", "넣지 않음", "차이(넣음−안 넣음)", "구간", "판정"]]
    return table(pc, idx=True), table(pb, fmt={"차이(넣음−안 넣음)": lambda v: f"{v:+.4f}", "넣지 않음": lambda v: f"{v:.4f}"})


# ---------- 조립 ----------
fa, fb = flow(fl)
t_sh1, t_sh2, t_sh3, t_sh4 = shap_tables()
t_pc, t_pb = policy_tables()
ychart = ytrade(YT[YT.code.isin([c for c in ycodes if c != "Y16"])].dropna(subset=["lead"]))
fig1 = img64(os.path.join(O7, "fig1_계절조정.png"))

r19 = S.loc["R19"]
r00 = S.loc["R00"]
ar = S.loc["AR"]


def bt(code, m):
    r = BJ[(code, m)]
    return f"{r.차이:+.3f} [{r.하한:+.3f}, {r.상한:+.3f}]"


CSS = """
:root{--ink:#191919;--ink2:#5c5c5c;--line:#e4e4e0;--bg:#fbfbf9;--good:#257de0;--bad:#f47230}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:'Pretendard','Malgun Gothic','Apple SD Gothic Neo',sans-serif;font-size:15px;line-height:1.65}
header{background:#1f2a44;color:#fff;padding:28px 6vw 22px}header h1{margin:0 0 6px;font-size:26px}header p{margin:2px 0;color:#cfd6e6;font-size:13.5px}
nav{position:sticky;top:0;z-index:5;background:#fff;border-bottom:1px solid var(--line);padding:8px 6vw;display:flex;flex-wrap:wrap;gap:6px}
nav a{font-size:13px;color:var(--ink);text-decoration:none;padding:4px 10px;border-radius:14px;background:#f0f0ec}nav a:hover{background:#dfe8f6}
main{max-width:1180px;margin:0 auto;padding:10px 4vw 60px}section{margin:34px 0 10px}h2{font-size:21px;border-bottom:2px solid var(--ink);padding-bottom:6px;margin:0 0 14px}
h3{font-size:16.5px;margin:22px 0 8px}h4{font-size:15px;margin:14px 0 4px}.lead{font-size:16px}
.box{background:#fff;border:1px solid var(--line);border-left:5px solid var(--good);padding:12px 16px;margin:12px 0;border-radius:6px}
.box.warn{border-left-color:var(--bad)}.box.gray{border-left-color:#999}.box ul{margin:4px 0;padding-left:20px}
table{border-collapse:collapse;margin:8px 0 6px;font-size:13px;background:#fff;width:auto;max-width:100%}
th,td{border:1px solid var(--line);padding:4px 8px;text-align:right;vertical-align:top}th{background:#f1f1ec;text-align:center;font-weight:600}
td.l,td:first-child{text-align:left}td.g{color:var(--ink2);font-size:12px;white-space:nowrap}.d{display:block;font-size:11px;color:var(--ink2)}
td.good{background:#e3eefb}td.good .d{color:#1259a8;font-weight:600}td.bad{background:#fde9de}td.bad .d{color:#b3470f;font-weight:600}td.ns .d{color:#8a8a8a}
tr.final td{border-top:2px solid var(--ink);border-bottom:2px solid var(--ink);font-weight:600}tr.baseRow td{background:#fff8dc}tr.hl td{background:#f3efff}
td.pick{background:#e3eefb;font-weight:700}td.up{color:#1259a8;font-weight:600}td.down{color:#b3470f;font-weight:600}
table.list td{text-align:left;font-size:12.5px}table.list td:nth-child(-n+2){white-space:nowrap}table.list td:nth-child(3){min-width:220px}td.j-ok{background:#e3eefb;font-weight:600}td.j-no{background:#f4f4f1;color:#666}td.j-mid{background:#fffaf0}
.cap{font-size:12.5px;color:var(--ink2);margin:2px 0 14px}.chart{width:100%;height:auto;background:#fff;border:1px solid var(--line);border-radius:6px;margin:6px 0}
.chart .lab{font-size:12px;fill:#191919}.chart .ax{font-size:11px;fill:#666}.chart .pt{font-size:13px;font-weight:600;fill:#191919}
.flow{display:flex;flex-wrap:wrap;gap:8px;align-items:stretch;margin:10px 0}.flow div{flex:1 1 150px;background:#fff;border:1px solid var(--line);border-radius:6px;padding:8px 10px;font-size:13px}
.flow div b{display:block;font-size:13.5px}.flow .on{border:2px solid var(--good)}.legend{font-size:12.5px;color:var(--ink2)}
.legend i{display:inline-block;width:11px;height:11px;border-radius:50%;margin:0 4px -1px 10px}.two{display:grid;grid-template-columns:1fr 1fr;gap:18px}
@media(max-width:900px){.two{grid-template-columns:1fr}}img.fig{max-width:100%;border:1px solid var(--line);border-radius:6px;background:#fff}
tr.grp td{background:#f1f1ec;text-align:left;font-weight:700;font-size:12px;color:#444}td.nm{min-width:210px}.scroll{overflow-x:auto}details{margin:8px 0}summary{cursor:pointer;color:#1259a8}
"""

NAV = [("s1", "1. 한눈에"), ("s2", "2. 실험 전체 성적"), ("s3", "3. 최종 모델이 정해진 길"), ("s4", "4. 실거래 지수"), ("s5", "5. 예측 기간"),
       ("s6", "6. 국면·지역"), ("s7", "7. 정책 × 매매"), ("s8", "8. 동인 단위 Shapley"), ("s9", "9. 시도 전체 목록"), ("s10", "10. 한계·남은 일"), ("ap", "부록")]

body = f"""
<header><h1>중간발표 이후 시도와 원인 분석 — 최종 정리</h1>
<p>F_v6 서브실험(12/04)과 F_v7 교수님 의견 대응(12/04~05)을 합쳐 다시 정리 · 2026-12-06</p>
<p>모든 숫자 = 같은 조건: Y = R-ONE 아파트 월세지수 6개월 뒤 변화율 · 17개 시·도 · 최근 4년 롤링 윈도우, 매달 다시 학습 · 급등 ≥ +1%, 급락 ≤ −1% · 평가 2021.01~2026.02 (62개월 × 17 = 1,054번)</p></header>
<nav>{''.join(f"<a href='#{a}'>{b}</a>" for a, b in NAV)}</nav>
<main>

<section id="s1"><h2>1. 한눈에</h2>
<p class="lead">중간발표 대비 <b>급락 경보만 확실히 좋아졌고</b>, 변화율과 급등은 비슷한 수준이다. 최종 모델은 <b>경제변수 32개 + 심리 지역차</b>(실거래·정책 X 없음)이고, 과제마다 다른 모델을 쓴다(변화율 앙상블3 · 급등 앙상블1 · 급락 XGB).</p>
<div class="flow">
<div><b>중간발표</b>경제변수 47개<br>4년 롤링 · 6개월</div>
<div><b>F_v3~F_v4 (11월)</b>실거래 지수 제작<br>비정형 변수 시험</div>
<div><b>팀 최종 ① (12/03)</b>47 + 실거래 X 3 + 정책 3</div>
<div><b>F_v6 서브실험 (12/04)</b>같은 코드로 17개 실험<br>→ 심리 지역차·32개 정리가 경보에 효과</div>
<div><b>교수님 의견 (12/04)</b>실거래 X는 자기모순<br>Y는 하나만</div>
<div><b>F_v7 (12/04~05)</b>실거래 Y 13가지 다듬기 실패<br>실거래 X 빼고 다시</div>
<div class="on"><b>★ 최종 모델</b>32개 + 심리 지역차<br>급락 경보 유의한 개선</div>
</div>

<h3>최종 모델 성적표 (1,054번 예측)</h3>
<table class="exp"><tr><th>입력</th>{''.join(f'<th>{MSHORT[m]}</th>' for m in MET)}</tr>
<tr><td class="l">단순 모형(AR, 지난 월세만)</td>{''.join(sigcell('AR', m) for m in MET)}</tr>
<tr class="baseRow"><td class="l">중간발표 입력 (경제변수 47)</td>{''.join(sigcell('R00', m) for m in MET)}</tr>
<tr class="final"><td class="l">★ 최종 모델 (32개 + 심리 지역차)</td>{''.join(sigcell('R19', m) for m in MET)}</tr>
<tr><td class="l">참고: 최종 + 정책 + 실거래 X (F_v6 최고 조합)</td>{''.join(sigcell('S15', m) for m in MET)}</tr></table>
<p class="cap">작은 숫자 = 중간발표 입력 대비 차이. <b style="color:#1259a8">파랑 = 유의한 개선</b>, <b style="color:#b3470f">주황 = 유의한 악화</b>, 회색 = 유의하지 않음 (6개월 블록 부트스트랩 2,000회, 95% 구간에 0이 없으면 유의). 칸에 마우스를 올리면 구간이 보인다. 변화율 오차는 낮을수록, 나머지는 높을수록 좋음.</p>

<div class="box"><b>핵심 다섯 줄</b><ul>
<li><b>급락 경보:</b> PR-AUC {r00['급락 PR-AUC']:.3f} → {r19['급락 PR-AUC']:.3f} ({bt('R19', '급락 PR-AUC')}), F1 {r00['급락 F1']:.3f} → {r19['급락 F1']:.3f}, BSS {r00['급락 BSS']:.3f} → {r19['급락 BSS']:.3f} — 세 지표 모두 유의한 개선.</li>
<li><b>급등 경보:</b> PR-AUC {r00['급등 PR-AUC']:.3f} → {r19['급등 PR-AUC']:.3f} ({bt('R19', '급등 PR-AUC')}) — 좋아졌지만 유의하지 않음.</li>
<li><b>변화율:</b> 오차 {r00['변화율 오차 (앙상블3)']:.3f} → {r19['변화율 오차 (앙상블3)']:.3f} — 차이 없음. 단순 모형(AR) {ar['변화율 오차 (앙상블3)']:.3f}보다는 확실히 작음.</li>
<li><b>효과가 남은 새 자료는 심리 지역차 하나.</b> 실거래 X는 효과가 있었지만(급락) 교수님 의견(같은 월세를 다른 방식으로 잰 것 → 자기모순)으로 참고 모델로만 둠. 정책·유튜브·규제지역·역전세·네이버는 효과 없음.</li>
<li><b>실거래 지수를 Y로:</b> 계절조정·평활 13가지를 해도 R-ONE을 대신하지 못함 → Y는 R-ONE 하나.</li></ul></div>
<div class="box gray"><b>이번 정리에서 바뀐 점 (12/04 F_v6 보고서 대비)</b><ul>
<li>평가 기간을 최종 발표와 같은 <b>2021.01~2026.02 (1,054번)</b>로 통일 (F_v6 보고서는 2026.03까지 1,071번). 숫자가 소수 셋째 자리에서 조금 다르다.</li>
<li>'유의'의 기준을 <b>블록 부트스트랩</b>으로 바꿈 (F_v6 보고서는 '난수만 바꿔 다시 돌린 흔들림 ±2σ'). 부트스트랩은 '평가한 기간이 달랐다면'까지 따지므로 더 엄격하다 → 실거래 X 단독(S01)의 급락 개선은 이 기준으로는 유의하지 않다.</li>
<li>F_v7 결과(교수님 의견 대응·최종 모델·국면·정책 × 매매·동인 단위 Shapley)와 12/04~06 시도를 더함.</li></ul></div>
</section>

<section id="s2"><h2>2. 실험 전체 성적 — 같은 기간 · 같은 채점</h2>
<p>모든 실험은 중간발표 입력(경제변수 47개)에서 표시한 열만 넣거나 뺀 것이다. 모형(RF·ET·XGB·AR), 학습 방법, 평가 기간은 모두 같다. 모든 실험에 월세 자체 흐름(지난 1·3·6개월 변화)과 지역 더미가 들어간다.</p>
<h3>중간발표 대비 차이 (점 = 차이, 선 = 95% 구간)</h3>
<p class="legend"><i style="background:{C_GOOD}"></i>유의한 개선<i style="background:{C_BAD}"></i>유의한 악화<i style="background:{C_NS}"></i>유의하지 않음 · 세 칸 모두 오른쪽이 좋아짐 · 점에 마우스를 올리면 숫자</p>
{forest([c for c in order if c not in ('S16', 'S17')])}
<p class="cap">월세 자체 흐름만 쓴 두 실험(S16·S17)은 차이가 너무 커서(변화율 오차 +0.13~0.16) 그림에서 뺐다. 표에는 있다.</p>
<h3>전체 표</h3>
{exp_table()}
<p class="cap">변화율 = 앙상블3, 급등 = 앙상블1, 급락 = XGB (최종 모델의 과제별 모델로 통일). 노란 줄 = 비교 기준, 굵은 테두리 = 최종 모델.</p>

<h3>묶음별로 읽기 — 무엇이 됐고 왜 안 됐나</h3>
<table class="list"><tr><th>묶음</th><th>결과</th><th>왜</th></tr>
<tr><td>실거래 X (S01)</td><td>급락 PR-AUC +{S.loc['S01','급락 PR-AUC']-r00['급락 PR-AUC']:.3f}, F1 +{S.loc['S01','급락 F1']-r00['급락 F1']:.3f}. 방향은 좋지만 부트스트랩으로는 유의하지 않음</td><td>실거래 지수가 R-ONE보다 약 3개월 먼저 움직임. 다만 같은 월세를 다른 방식으로 잰 지수라 '자기모순' → 참고용</td></tr>
<tr><td>정책 (S02~S04)</td><td>빼도·바꿔도·더해도 거의 같음 (S03 급락 BSS만 유의)</td><td>정책지수의 78~88%를 기존 변수(금리·대출·심리)가 이미 설명. 정책은 가격이 움직인 뒤 나오는 경우가 많음(후행)</td></tr>
<tr><td>심리 지역차 (S05)</td><td>급락 PR-AUC +{S.loc['S05','급락 PR-AUC']-r00['급락 PR-AUC']:.3f}, F1 +{S.loc['S05','급락 F1']-r00['급락 F1']:.3f} (F1 유의)</td><td>'이 시·도가 전국보다 얼마나 비관적인가' = 트리가 스스로 만들기 어려운 상대값. 어느 시·도가 먼저 꺾이는지 가름</td></tr>
<tr><td>규제지역·역전세·유튜브 (S06~S08)</td><td>효과 없음. 규제지역·유튜브는 변화율 오차가 오히려 유의하게 커짐</td><td>규제는 후행·드묾, 역전세는 전세가격과 겹침, 유튜브는 2017년 이전 자료 없음·지방 언급 적음·선행하지 않음</td></tr>
<tr><td>네이버 검색량 (S09·R24, 12/06 원자료로 재실행)</td><td>효과 없음. 중간발표 입력에 더해도(S09) 최종 모델에 더해도(R24) 좋아지지 않음 (R24 급락 PR-AUC {S.loc['R24', '급락 PR-AUC']:.3f} vs 최종 {r19['급락 PR-AUC']:.3f})</td><td>전국 계열은 기존 변수로 76~92% 설명(소비심리·전세와 같은 정보), 시도 상대 관심은 학습기와 평가기의 관계가 달라 배울 신호가 없음</td></tr>
<tr><td>조합 (S10~S12)</td><td>팀 최종 ①(S10)은 변화율만 유의하게 좋아짐 ({S.loc['S10','변화율 오차 (앙상블3)']:.3f}). 심리를 더하면(S12) 급락 PR-AUC·F1 유의</td><td>실거래 X + 정책은 변화율에, 심리 지역차는 급락에 도움</td></tr>
<tr><td>32개로 정리 (S13~S15)</td><td>급락이 더 좋아짐 (S15 급락 PR-AUC {S.loc['S15','급락 PR-AUC']:.3f}, F1 {S.loc['S15','급락 F1']:.3f}). 변화율은 비슷</td><td>성과를 보기 전에 중복 8 + 자료 품질 7을 뺌 → 비슷한 변수끼리 나눠 갖던 신호가 또렷해짐</td></tr>
<tr><td>경제변수 빼기 (S16·S17)</td><td>모든 지표가 크게 나빠짐 (변화율 {S.loc['S16','변화율 오차 (앙상블3)']:.3f}, 급락 PR-AUC {S.loc['S16','급락 PR-AUC']:.3f})</td><td>경제변수는 꼭 필요. ④ 임대시장 수급 4개만으로는 크게 못 미침</td></tr>
<tr><td>교수님 의견 뒤 (R18·R19)</td><td>실거래 X를 빼도 급락 경보 개선 유지 (R19 급락 PR-AUC {r19['급락 PR-AUC']:.3f}). 정책을 더한 R18도 거의 같음</td><td>급락 개선의 원천이 심리 지역차·32개 정리에 있었음 → 실거래 X 없이 최종</td></tr>
<tr><td>다듬은 실거래 X (R21~R23)</td><td>효과 없음, 급락 BSS는 오히려 나빠짐(R22·R23)</td><td>다듬으면 실거래 X의 장점(3개월 선행)이 사라짐 (4장)</td></tr>
</table>
</section>

<section id="s3"><h2>3. 최종 모델이 정해진 길</h2>
<table class="exp"><tr><th>단계</th><th>입력</th>{''.join(f'<th>{MSHORT[m]}</th>' for m in MET)}<th>이 단계에서 정한 것</th></tr>
<tr class="baseRow"><td>출발</td><td class="l">R00 중간발표 입력 (47)</td>{''.join(sigcell('R00', m) for m in MET)}<td class="l">비교 기준</td></tr>
<tr><td>12/03</td><td class="l">S10 팀 최종 ① (+ 실거래 X + 정책)</td>{''.join(sigcell('S10', m) for m in MET)}<td class="l">변화율만 조금 개선</td></tr>
<tr><td>12/04</td><td class="l">S12 + 심리 지역차</td>{''.join(sigcell('S12', m) for m in MET)}<td class="l">급락 개선의 큰 몫</td></tr>
<tr><td>12/04</td><td class="l">S15 32개로 정리</td>{''.join(sigcell('S15', m) for m in MET)}<td class="l">경보 최고 (F_v6 추천)</td></tr>
<tr><td>12/04 교수님</td><td class="l">R18 실거래 X 뺌 (정책은 둠)</td>{''.join(sigcell('R18', m) for m in MET)}<td class="l">실거래 X = 자기모순 → 뺌</td></tr>
<tr class="final"><td>최종</td><td class="l">R19 정책도 뺌</td>{''.join(sigcell('R19', m) for m in MET)}<td class="l">정책은 효과 없음 → 웹 설명용으로만</td></tr></table>
<div class="box"><b>왜 이 모델인가</b><ul>
<li><b>실거래 X를 뺀 이유:</b> Y(R-ONE 월세)를 맞히려고 같은 월세를 다른 방식으로 잰 지수를 넣는 것은 자기모순 (12/04 교수님). 빼도 급락 경보 개선은 거의 그대로였다 (S15 → R18).</li>
<li><b>정책을 뺀 이유:</b> 넣어도 빼도 차이가 없음 (R18 ≈ R19, 블록 부트스트랩으로도 차이 없음). 정책지수는 웹 서비스에서 '정책 설명'에 씀.</li>
<li><b>32개:</b> 중복 8 + 자료 품질 7을 <b>성과를 보기 전에</b> 골라 뺌 (금리 묶음 5, 인구 ↔ 세대수, 가계신용 ⊃ 가계대출, 거래량 2, 연간 자료, 결측 많은 신축허가, 정책대출, 임금 2, 매매 실거래). 성과·통계로 고른 줄이기(VIF·SHAP 상위 N개)는 모두 나빠졌다.</li>
<li><b>과제별 모델:</b> 변화율은 앙상블3(최근 1년 오차가 작은 모델에 큰 비중)이 가장 정확, 급등은 앙상블1(RF·ET·XGB 평균), 급락은 XGB가 앙상블1보다 F1이 높음(경보를 덜 남발).</li></ul></div>
<div class="box warn"><b>주의:</b> 32개 세트·과제별 모델은 같은 평가 기간을 보며 골랐기 때문에 다소 낙관적일 수 있다. 앞으로 새 달 자료로 계속 확인해야 한다.</div>
<h3>최종 모델의 모델별 성적 (파란 칸 = 과제별로 쓰는 모델)</h3>
{per_model()}
<p class="cap">앙상블2·3은 추세(%)와 회귀 오차로 섞는 방식이라 확률(경보)을 내지 않는다. 단순 모형(AR)의 경보는 따로 학습한 로지스틱 분류기.</p>
</section>

<section id="s4"><h2>4. 실거래 지수 — Y로는 실패, X로는 '빠른 신호'</h2>
<p>국토부 전월세 실거래(약 330만 건)로 월세지수를 직접 만들었다(단지×면적 고정효과, 매달 그때까지 자료만 쓰는 실시간판). F_v3(11/25)에서 지수 만드는 법 9가지를 Y로 써 봤지만 급락 ROC 0.47~0.63으로 R-ONE(0.95)에 크게 못 미쳤다. 교수님 의견(계절·분기 요소를 반영해 스무딩한 뒤 다시)에 따라 F_v7에서 13가지를 더 해 봤다.</p>
<div class="two"><div><h3>실거래 지수에는 이사철 계절성이 있다</h3><img class="fig" src="{fig1}" alt="실거래 월세지수 원지수·계절조정·평활과 달별 평균 변화">
<p class="cap">여름~가을(7~10월) 오르고 봄(3~5월) 내림, 17개 시·도 중 9곳에서 유의. R-ONE에는 이런 계절성이 없다.</p></div>
<div><h3>다듬을수록 맞히기 쉬워지지만, 늦어진다</h3>{ychart}
<p class="cap">점 = 다듬는 법 하나. 위로 갈수록 경제변수가 쓸모 있음(단순 모형보다 정확), 오른쪽일수록 R-ONE보다 먼저 움직임. 어떤 방법도 R-ONE(파란 점선)에 닿지 못하고, 오래 평균할수록(Y22·Y24·Y26) 늦어진다.</p></div></div>
<h3>실거래 Y 다듬기 13가지</h3>
{ytable()}
<p class="cap">급등·급락 기준은 Y마다 변동 크기가 달라, R-ONE(±1%)과 같은 사건 비율(급등 37%, 급락 9%)이 되도록 Y마다 따로 정함. 급락 PR-AUC의 무작위 수준 = 사건 비율 0.09. 보라 줄 = 그나마 가장 나은 Y13. Y16은 목표를 양쪽(미래 포함) 추세로 만들어 선행 비교에서 뺌.</p>
<div class="box"><b>왜 Y로는 안 되나</b><ul>
<li><b>자기 흐름이 없다:</b> R-ONE은 지난달 변화가 다음 달에도 이어진다(월 변화 자기상관 0.84). 실거래 원지수는 −0.11. R-ONE 예측력의 대부분이 이 '자기 흐름'에서 나온다.</li>
<li><b>다듬으면 자기 흐름이 생기지만</b>(Y22 0.95, Y26 0.97) 그것은 평균을 내서 만든 흐름이라, 맞히는 힘이 경제변수가 아니라 평균 자체에서 나온다(단순 모형 대비 개선 −0.4%·6.1%). 동시에 R-ONE보다 늦어진다(원지수 3개월 먼저 → Y13 0 → Y22·Y26 2개월 늦게).</li>
<li><b>결론:</b> '정확하면서 빠른' R-ONE을 대신할 실거래 Y는 없다 → <b>Y는 R-ONE 하나</b>. 실거래 계절조정 + 3개월 평균(Y13)은 보조 지표로만.</li></ul></div>
<h3>다듬은 실거래 지수를 X로 넣으면 (Y = R-ONE)</h3>
{xtable()}
<p class="cap">원지수(S01)만 급락이 좋아지는 방향이고, 다듬은 지수는 효과가 없거나(R21) 급락 BSS가 오히려 나빠진다(R22·R23). 실거래 X의 가치는 '3개월 먼저'인데 다듬으면 사라진다. 그래서 참고 모델에는 원지수를 쓴다.</p>
</section>

<section id="s5"><h2>5. 예측 기간 — 3·6·12개월</h2>
{horizon_table()}
<p class="cap">공통 평가 2021.01~2025.09 (12개월 뒤 정답이 있는 달까지), 사건 기준 ±1% 그대로. '무작위' = 사건 비율(PR-AUC의 바닥).</p>
<div class="box"><b>6개월을 유지하는 이유</b><ul><li><b>3개월:</b> 월세 자체 흐름만으로 대부분 맞힘 → 경제변수가 더할 몫이 작고, 중간발표 입력이 오히려 조금 낫다.</li>
<li><b>12개월:</b> 단순 모형(AR)을 겨우 넘거나 못 넘음, 급등 ROC 0.52~0.61로 거의 무작위.</li>
<li><b>6개월:</b> 단순 모형 대비 개선이 가장 크고(14~16%) 경보도 쓸 만함 → 정책 대응에 필요한 시간도 확보.</li></ul></div>
</section>

<section id="s6"><h2>6. 국면·지역 — 어디서 잘 되고 어디서 약한가</h2>
<h3>전국 흐름 (17개 시·도 평균, 최종 모델)</h3>
{fa}{fb}
<p class="cap">위: 실제 6개월 뒤 변화와 예측. 아래: 급락 확률 평균과 실제 급락이 난 시·도 비율. 그림에 마우스를 올리면 달별 숫자.</p>
<h3>국면별 성적</h3>
{phase_table()}
<p class="cap">'무작위' = 그 국면의 급락 비율. 상승기·재상승기는 급락이 15·21번뿐이라 PR-AUC가 크게 흔들린다.</p>
<div class="box"><ul>
<li><b>하락기(22.07~23.06)에 가장 잘 됨:</b> 변화율 오차 1.11(단순 모형) → 0.84, 급락 PR-AUC 0.82(무작위 0.30). 급락 62번 중 대부분이 이 국면.</li>
<li><b>전환 시점은 늦다:</b> 전국 평균 6개월 변화가 음(−)으로 바뀐 달 — 실제 2022.08, 최종 예측 2022.12 (4개월 늦음), 단순 모형 2023.01. 양(+) 전환 — 실제 2023.06, 최종 2023.08 (2개월 늦음), 단순 모형 2023.08. 단순 모형보다는 같거나 빠르지만 꺾이기 전에 미리 알리는 힘은 약하다.</li>
<li><b>재상승기의 국지 하락은 약함:</b> 급락 PR-AUC 0.46 (무작위 0.04보다는 높음).</li></ul></div>
<h4>하락기 앞부분: 급등과 급락 확률 (시·도 평균)</h4>
{down_months()}
<p class="cap">처음 4개월은 아직 '오르는 장'으로 보고, <b>22.11부터 급락 확률이 급등 확률을 앞지른다</b> → 전환 시점 한계의 근거. 하락기 전체 평균 급락 확률은 20.9%로 실제 30.4%보다 낮지만(4년 학습 기간에 급락이 드물어 확률 크기가 보수적), 급락이 난 곳 평균 51.1% vs 안 난 곳 7.6%로 잘 가른다.</p>
<h3>시·도별 (단순 모형 대비 개선이 작은 순)</h3>
{region_table()}
<p class="cap">경남·광주는 단순 모형보다 나쁘고, 세종·서울은 거의 같다. 급락 PR-AUC는 시·도 안에서 사건이 몇 번뿐이라(0~30번) 흔들림이 크다. 시·도 안에서만 보면 중간발표보다 낮은 곳도 있지만, 전체로는 좋아졌다 → 최종 모델의 개선은 '어느 시·도가 더 위험한가'를 가르는 힘(심리 지역차)에서 온다.</p>
</section>

<section id="s7"><h2>7. 정책 × 매매 — 정책지수는 매매와 더 함께 움직인다</h2>
<p>새 정책지수 = 정부 발표 60건(71건 중 청약 11건 제외)을 방향 × 강도로 점수화해 대출·세제·임대차 3갈래로 최근 12개월 합. 교수님 의견에 따라 월세뿐 아니라 매매와도 비교했다.</p>
<div class="two"><div><h3>상관 (전국 평균)</h3>{t_pc}<p class="cap">2021년 이후는 세제·임대차 기조가 매매와 더 강하게 함께 움직인다. 2020년 이전만 보면 월세 쪽이 높다. 상관이 + 라는 것은 '오를 때 규제가 강해졌다' = 정책이 가격을 <b>뒤따른</b> 것으로 읽는 게 자연스럽다.</p></div>
<div><h3>예측에 넣으면 (넣음 − 안 넣음, 블록 부트스트랩)</h3>{t_pb}<p class="cap">매매 급등 확률만 유의하게 좋아짐(Brier −3.6%). 월세는 어떤 지표도 차이 없음.</p></div></div>
<div class="box gray">결론: 정책지수는 <b>예측력을 더하지 않는 해석 지표</b>. 정책의 78~88%가 기존 변수로 설명되고, 가격을 뒤따르는 경우가 많다. 웹 서비스에서 '이번 정책이 어떤 방향인가'를 설명하는 데 쓴다.</div>
</section>

<section id="s8"><h2>8. 동인 단위 Shapley — 무엇이 예측을 움직였나</h2>
<p><b>방법:</b> 변수 하나하나가 아니라 6개 동인 + 월세 자체 흐름 + 지역 더미(8묶음)를 묶음째 넣고 빼며 256개 조합을 모두 계산했다. 매달 다시 학습한 바로 그 모델(급등 앙상블1, 급락 XGB, 변화율은 트리 부분인 앙상블1)로 1,054번 예측을 설명한다. 빠진 묶음은 그 달 학습 기간의 값 30행으로 바꿔 평균. 기여는 '모델 예측에 대한 기여'이지 인과 효과가 아니다.</p>
<div class="box gray"><b>왜 이 방법:</b> 변수 단위 SHAP은 닮은 변수끼리 몫을 나눠 갖아 각각 작아 보이고, 상호작용 몫(예측의 약 41%)을 나누기 어렵다. 묶음째 계산하면 이 문제가 없고, 묶음 수가 8개라 근사 없이 모든 조합을 계산할 수 있다.</div>
<div class="two"><div><h3>경제 동인 5개 안에서의 몫</h3>{t_sh1}<p class="cap">올리든 내리든 움직인 크기(절대값)를 경제 동인 5개 합 100%로 나눈 비율, 방향 없음. 세 과제 모두 ⑤ 시장심리(심리 지역차 포함)가 크고, 급등은 ⑥ 금리·대출·거시가 가장 크다.</p></div>
<div><h3>경제 동인 밖의 몫 (전체 예측 대비)</h3>{t_sh2}<p class="cap">③ 매매·전세 가격과 월세 자체 흐름은 월세와 함께 움직이는 '결과'이고, 지역 더미는 지역 차이라 '왜 움직였나'를 알려 주지 못해 해석에서 따로 둔다.</p></div></div>
<h3>국면별 평균 기여 (확률을 몇 %p 올리고 내렸나)</h3>
{t_sh3}
<p class="cap">파랑 = 1%p 이상 올림, 주황 = 1%p 이상 내림. 상승기엔 ⑥ 금리·대출·거시가 급등 확률을 +17%p 올렸고, 하락기엔 ⑤ 시장심리가 급락 확률을 올리고 급등 확률을 내렸다. 올림·내림이 상쇄된 평균이라 몫(위 표)과 순서가 다를 수 있다.</p>
<h3>합계 검산: 기준값 + 8개 기여 합 = 예측 확률</h3>
{t_sh4}
<p class="cap">지역·달마다 '기준값(그 달 학습 기간의 평균 예측) + 8개 기여 합 = 예측 확률'이 정확히 맞는다(Shapley의 효율성). 기준값이 국면마다 다른 것은 4년 학습 기간이 굴러가며 '평소 비율'이 바뀌기 때문. 급등·급락 확률은 서로 다른 모델이라 더해서 100%가 되지 않는다.</p>
</section>

<section id="s9"><h2>9. 시도 전체 목록 — 해 본 것, 된 것, 안 된 것</h2>
<p>중간발표 이후 시도 <b>{n_all}건</b> 중 채택 <b>{n_ok}건</b>, 실패·효과 없음 <b>{n_no}건</b>. 중간발표 전에도 20가지를 시험했다.</p>
<h3>분야별 한 줄 요약</h3>
<table class="list"><tr><th>분야</th><th>요약</th></tr>
<tr><td>데이터 (X)</td><td>최종에 남은 새 자료는 심리 지역차 하나. 실거래 X는 효과가 있었지만 자기모순으로 참고 모델로만. 대출규제 보정·규제지역·실거래 시차·역전세·유튜브·네이버·실거래 갭·다듬은 실거래 X는 효과 없음.</td></tr>
<tr><td>Y 정의</td><td>실거래 Y는 지수 방법 9가지(F_v3) + 계절조정·평활 13가지(F_v7) + 확산·국면까지 해 봤지만 R-ONE에 크게 못 미침 → Y는 R-ONE 하나. 사건 기준은 분위수·경로·±1.5·±2.0·24개월을 거쳐 ±1% 끝점 유지.</td></tr>
<tr><td>정책</td><td>보정(V078) → LLM 채점 v1(과포함) → v2(강도 구분 안 됨) → 강도 v4(효과 없음) → 손목록 3열(변화율만 작게). 매매와는 더 함께 움직임. 결론: 예측보다 해석·설명 도구.</td></tr>
<tr><td>모형·방법</td><td>4년 롤링 트리 + 과제별 모델(변화율 앙상블3 · 급등 앙상블1 · 급락 XGB). 학습창·튜닝·확률 보정·클래스 가중치는 효과가 엇갈리거나 없음. 예측 기간은 6개월 유지.</td></tr>
<tr><td>변수 줄이기</td><td>성과·통계로 고른 축소는 모두 악화. 중복·자료 품질로 미리 고른 32개 세트만 경보가 좋아짐 → 최종에 채택.</td></tr>
<tr><td>설명</td><td>중간발표 TreeSHAP → 변수 단위 롤링 SHAP → 동인 단위 Shapley(채택). 경제 동인 중 시장심리·금리·대출·거시가 큼.</td></tr>
<tr><td>해외</td><td>22개 도시 조사 + 미국 30개 대도시 같은 코드. 임대료 개념·주기·제도가 달라 같은 기준 비교는 불가 → 제외.</td></tr></table>
<h3>중간발표 이후 (11/04 ~ 12/06) — 날짜순</h3>
<p class="cap">평가 조건이 행마다 다르다(11/07 결과는 평가 2019.12~, F_v3~F_v6는 2021.01~2026.03, F_v7 이후는 2021.01~2026.02). 숫자는 같은 행 안의 '전 → 후'로만 읽는다.</p>
{list_table(T_AFTER, judge_col=jc)}
<details><summary>중간발표 전 (9월 ~ 10/20) 펼치기</summary>{list_table(T_BEFORE, judge_col=T_BEFORE[0].index('판정') if '판정' in T_BEFORE[0] else None)}</details>
<details><summary>계획했지만 하지 않은 것 펼치기</summary>{list_table(T_NOT)}</details>
</section>

<section id="s10"><h2>10. 한계와 남은 일</h2>
<div class="box warn"><ul>
<li><b>자료가 짧다:</b> 월세지수 2015.07~, 평가 1,054번 중 급등 392·급락 98번, 하락 국면은 2022~23년 한 번(급락 62번). 그래서 전환 시점을 맞추는 데 한계(하락 전환 약 4개월 늦음).</li>
<li><b>월세는 덜 민감하다:</b> 6개월 변화의 출렁임이 매매의 약 1/3(1.40% vs 4.08%). 금리·정책이 전세·매매를 거쳐 천천히 전달된다.</li>
<li><b>후행하는 정보가 많다:</b> 정책·규제는 가격이 움직인 뒤 나오는 경우가 많아 미리 알리는 신호가 되기 어렵다.</li>
<li><b>이미 입력이 많다:</b> 정책지수의 78~88%를 기존 변수가 설명, 검색량 ≈ 심리, 역전세 ≈ 전세가격.</li>
<li><b>선택의 낙관성:</b> 32개 세트·과제별 모델은 같은 평가 기간을 보며 골랐다.</li></ul></div>
<div class="box"><b>남은 일</b><ul><li>새 달 자료로 계속 업데이트하며 확인 (선택의 낙관성 점검).</li><li>웹 서비스용 '이번 달 기준 6개월 뒤 예측·경보' 스크립트 (최종 모델 코드에서).</li>
<li>입력표를 원자료부터 한 번에 만드는 자동화.</li><li>네이버 검색량 자동 수집 (지금은 데이터랩 화면에서 받은 엑셀, API는 결제수단 등록 필요).</li></ul></div>
</section>

<section id="ap"><h2>부록. 지표 읽는 법과 출처</h2>
<table class="list"><tr><th>지표</th><th>뜻</th><th>무작위·기준</th></tr>
<tr><td>변화율 오차</td><td>6개월 뒤 변화율 예측과 실제의 차이 절대값 평균 (%p). 낮을수록 좋음</td><td>0 예측 1.19, 단순 모형 0.77</td></tr>
<tr><td>PR-AUC</td><td>확률 높은 순으로 경보를 울렸을 때 실제 사건이 위쪽에 몰린 정도. 순서만 봄</td><td>무작위 = 사건 비율 (급등 0.37, 급락 0.09)</td></tr>
<tr><td>F1</td><td>확률이 학습 기간 사건 비율 이상이면 경보 → 적중과 놓침의 균형</td><td>—</td></tr>
<tr><td>BSS</td><td>1 − Brier / Brier(기준). 기준 = 학습 기간 사건 비율을 늘 그대로 말하는 것. 확률 크기까지 봄</td><td>0 = 기준과 같음, 음수 = 더 나쁨</td></tr>
<tr><td>유의</td><td>6개월 블록 부트스트랩 2,000회(같은 달 묶음을 다시 뽑기), 중간발표 대비 차이의 95% 구간에 0이 없으면 유의</td><td>seed 0</td></tr></table>
<p class="cap">출처: <code>06_F_v6_서브실험_원인분석_12-04</code>(서브실험 S00~S17), <code>07_F_v7_교수의견_계절조정Y_정책매매_12-04</code>(Y 다듬기·R18~R23·국면·예측 기간·정책 × 매매·Shapley). 같은 기간 재채점·부트스트랩 = <code>_종합정리_code_12-06/01_rescore.py</code>, 이 보고서 = <code>02_report.py</code>. 최종 모델 코드 = <code>03_Code/4_final_model</code>.</p>
</section>
</main>
"""

body = body.replace("<table", "<div class='scroll'><table").replace("</table>", "</table></div>")
page = f"<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>중간발표 이후 시도와 원인 분석 — 최종 정리</title><style>{CSS}</style></head><body>{body}</body></html>"
open(DST, "w", encoding="utf-8").write(page)
print("saved", DST, len(page) // 1024, "KB", "| 목록", n_all, n_ok, n_no)
