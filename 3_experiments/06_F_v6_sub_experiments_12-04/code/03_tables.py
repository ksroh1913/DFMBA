"""F_v6 3단계: 서브 실험 전체 성적표 (모든 모형 × 모든 지표) → 엑셀 한 파일 + CSV.
평가: 4년 창, 6개월 뒤, 결정월 2021-01~2026-03 (Y=실거래는 ~2026-02). 모두 이 PC에서 같은 코드·같은 난수로 실행.
모형
  변화율: 0예측, AR, 단순추세(6×past1), Ridge, RF, ET, XGB, E1(RF·ET·XGB 평균), E2(0.5·E1 + 0.5·단순추세), E3(적응 가중, ensemble_eval)
  급등·급락: 기준율(학습창 사건 비율), AR(Logit), Logit, RF, ET, XGB, E1(RF·ET·XGB 확률 평균)
지표
  변화율: MAE, RMSE, 방향 적중률(예측과 실제의 부호가 같은 비율)
  급등·급락: PR-AUC, ROC-AUC, F1·정밀도·재현율(확률 ≥ 학습창 기준율이면 경보), 경보 비율, Brier, BSS(기준율 대비 Brier 개선)
출력: out/03_서브실험_성적표.xlsx (시트: 읽는법·변화율·급등·급락·기준대비_차이·기간별·Y실거래), out/03_long.csv
"""
import os

import numpy as np
import pandas as pd
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
OUT = os.path.join(EXP, "analysis", "output")
NAME = {"S00_기준_중간발표": "S00 기준 (중간발표 입력: 경제변수 47개)",
        "S01_실거래X": "S01 기준 + 실거래 X",
        "S02_정책없음": "S02 기준 − 중간 정책(V078)",
        "S03_정책교체_새정책만": "S03 기준 − 중간 정책 + 새 정책",
        "S04_정책둘다": "S04 기준 + 새 정책 (정책 둘 다)",
        "S05_심리지역차": "S05 기준 + 심리 지역차",
        "S06_규제지역": "S06 기준 + 규제지역",
        "S07_역전세": "S07 기준 + 역전세",
        "S08_유튜브": "S08 기준 + 유튜브",
        "S09_네이버검색량": "S09 기준 + 네이버 검색량",
        "S10_최종_실거래X+정책둘다": "S10 최종 모형 = 기준 + 실거래 X + 새 정책",
        "S11_전체추가": "S11 기준 + 새 변수 전부",
        "S12_실거래X+정책둘다+심리지역차": "S12 최종 모형 + 심리 지역차",
        "S13_기준32개": "S13 기준을 32개로 (변수 조정: 15개 삭제)",
        "S14_최종32개": "S14 최종 모형을 32개로",
        "S15_최종+심리32개": "S15 최종 모형 + 심리 지역차를 32개로",
        "S16_모멘텀만": "S16 모멘텀만 (경제변수 0개)",
        "S17_모멘텀+임대수급": "S17 모멘텀 + ④ 임대시장 수급 4개",
        "Y01_Y실거래_X중간발표": "Y01 Y = 실거래 지수, X = 기준",
        "Y02_Y실거래_X중간발표+새정책": "Y02 Y = 실거래 지수, X = 기준 + 새 정책"}
PERIODS = {"전체 21.01~26.03": ("2021-01", "2026-03"), "상승기 21.01~22.06": ("2021-01", "2022-06"),
           "하락기 22.07~23.06": ("2022-07", "2023-06"), "재상승기 23.07~26.03": ("2023-07", "2026-03")}
REGM = ["Zero", "AR(Ridge)", "Mom1(h×past1)", "Ridge", "RF", "ET", "XGB", "E1", "E2", "E3"]
REGL = {"Zero": "0예측", "AR(Ridge)": "AR", "Mom1(h×past1)": "단순추세", "Ridge": "Ridge", "RF": "RF", "ET": "ET", "XGB": "XGB", "E1": "E1 트리평균", "E2": "E2 트리+추세", "E3": "E3 적응가중"}
CLSM = ["Clim", "AR(Logit)", "Logit", "RF", "ET", "XGB", "E1"]
CLSL = {"Clim": "기준율", "AR(Logit)": "AR", "Logit": "Logit", "RF": "RF", "ET": "ET", "XGB": "XGB", "E1": "E1 트리평균"}


def load(tag, end):
    p = pd.read_csv(os.path.join(OUT, f"모형결과_10차_{tag}", "predictions_h6.csv"), encoding="utf-8-sig")
    p = p[(p.W == 4) & (p.t >= "2021-01") & (p.t <= end)]
    w = p.pivot_table(index=["t", "region", "task"], columns="model", values="pred").reset_index()
    y = p.drop_duplicates(["t", "region", "task"]).set_index(["t", "region", "task"])[["y", "clim"]]
    w = w.join(y, on=["t", "region", "task"])
    w["E1"] = w[["RF", "ET", "XGB"]].mean(axis=1)
    w["E2"] = 0.5 * w["E1"] + 0.5 * w["Mom1(h×past1)"]
    ens = [d for d in os.listdir(OUT) if d.startswith(f"앙상블_{tag}_from")]
    if ens:
        e = pd.read_csv(os.path.join(OUT, ens[0], "앙상블예측_h6_W4.csv"), encoding="utf-8-sig")[["t", "region", "E3_적응가중"]]
        w = w.merge(e.assign(task="reg").rename(columns={"E3_적응가중": "E3"}), on=["t", "region", "task"], how="left")
    return w.dropna(subset=["y"])


def scores(w):
    rows = []
    r = w[w.task == "reg"]
    for m in REGM:
        if m not in r or r[m].isna().all():
            continue
        e = r.y - r[m]
        rows += [("변화율", REGL[m], "MAE", e.abs().mean()), ("변화율", REGL[m], "RMSE", np.sqrt((e ** 2).mean())),
                 ("변화율", REGL[m], "방향 적중률", (np.sign(r[m]) == np.sign(r.y)).mean())]
    for task, ko in (("up", "급등"), ("dn", "급락")):
        c = w[w.task == task]
        y = c.y.astype(int)
        if y.sum() == 0:
            continue
        brc = np.mean((c.clim - y) ** 2)
        for m in CLSM:
            p = c[m]
            a = (p >= c.clim).astype(int)
            br = np.mean((p - y) ** 2)
            rows += [(ko, CLSL[m], "PR-AUC", average_precision_score(y, p) if m != "Clim" else y.mean()),
                     (ko, CLSL[m], "ROC-AUC", roc_auc_score(y, p) if p.nunique() > 1 else 0.5),
                     (ko, CLSL[m], "F1", f1_score(y, a, zero_division=0)), (ko, CLSL[m], "정밀도", precision_score(y, a, zero_division=0)),
                     (ko, CLSL[m], "재현율", recall_score(y, a, zero_division=0)), (ko, CLSL[m], "경보 비율", a.mean()),
                     (ko, CLSL[m], "Brier", br), (ko, CLSL[m], "BSS", 1 - br / brc)]
        rows.append((ko, "(사건)", "사건 수", int(y.sum())))
        rows.append((ko, "(사건)", "사건 비율", y.mean()))
    return rows


long = []
for tag, nm in NAME.items():
    f = os.path.join(OUT, f"모형결과_10차_{tag}", "predictions_h6.csv")
    if not os.path.exists(f):
        print("아직 없음:", tag)
        continue
    w = load(tag, "2026-02" if tag.startswith("Y") else "2026-03")
    for pn, (a, z) in PERIODS.items():
        d = w[(w.t >= a) & (w.t <= z)]
        for task, m, met, v in scores(d):
            long.append({"실험": nm, "기간": pn, "과제": task, "모형": m, "지표": met, "값": v})
L = pd.DataFrame(long)
L.to_csv(os.path.join(EXP, "out", "03_long.csv"), index=False, encoding="utf-8-sig")

LOWER = {"MAE", "RMSE", "Brier"}
BASE = NAME["S00_기준_중간발표"]


def wide(df, task):
    d = df[df.과제 == task].pivot_table(index="실험", columns=["모형", "지표"], values="값", sort=False)
    order = [n for n in NAME.values() if n in d.index]
    mods = list(dict.fromkeys(df[df.과제 == task]["모형"]))
    mets = list(dict.fromkeys(df[df.과제 == task]["지표"]))
    cols = [(m, k) for m in mods for k in mets if (m, k) in d.columns]
    return d.loc[order, cols]


thin = Side(style="thin", color="BBBBBB")
HFILL = PatternFill("solid", fgColor="1F2A44")
H2FILL = PatternFill("solid", fgColor="DCE3EF")
BFILL = PatternFill("solid", fgColor="FFF4CC")


def write(ws, t, title, note, diff=False):
    ws.cell(1, 1, title).font = Font(bold=True, size=14)
    ws.cell(2, 1, note).font = Font(italic=True, color="555555")
    r0 = 4
    ws.cell(r0, 1, "실험").font = Font(bold=True, color="FFFFFF")
    ws.cell(r0, 1).fill = HFILL
    ws.cell(r0 + 1, 1).fill = HFILL
    prev = None
    start = 2
    for j, (m, k) in enumerate(t.columns, start=2):
        if m != prev:
            if prev is not None and j - 1 > start:
                ws.merge_cells(start_row=r0, start_column=start, end_row=r0, end_column=j - 1)
            c = ws.cell(r0, j, m)
            c.font, c.fill, c.alignment = Font(bold=True, color="FFFFFF"), HFILL, Alignment(horizontal="center")
            prev, start = m, j
        c = ws.cell(r0 + 1, j, k + (" ↓" if k in LOWER else ""))
        c.font, c.fill, c.alignment = Font(bold=True), H2FILL, Alignment(horizontal="center", wrap_text=True)
        c.border = Border(left=thin if m != (t.columns[j - 3][0] if j > 2 else None) else None)
    if len(t.columns) + 1 > start:
        ws.merge_cells(start_row=r0, start_column=start, end_row=r0, end_column=len(t.columns) + 1)
    for i, (idx, row) in enumerate(t.iterrows(), start=r0 + 2):
        c = ws.cell(i, 1, idx)
        c.font = Font(bold=idx == BASE)
        if idx == BASE:
            c.fill = BFILL
        for j, v in enumerate(row.values, start=2):
            if pd.notna(v):
                cc = ws.cell(i, j, float(v))
                k = t.columns[j - 2][1]
                cc.number_format = "0" if k == "사건 수" else ("+0.000;-0.000;0.000" if diff else "0.000")
                if idx == BASE:
                    cc.fill = BFILL
    n = len(t)
    for j, (m, k) in enumerate(t.columns, start=2):
        if k in ("사건 수", "사건 비율", "경보 비율") or n < 2:
            continue
        rng = f"{get_column_letter(j)}{r0 + 2}:{get_column_letter(j)}{r0 + 1 + n}"
        good, bad = "63BE7B", "F8696B"
        lo, hi = (good, bad) if (k in LOWER) else (bad, good)
        if diff:
            ws.conditional_formatting.add(rng, ColorScaleRule(start_type="min", start_color=lo, mid_type="num", mid_value=0, mid_color="FFFFFF", end_type="max", end_color=hi))
        else:
            ws.conditional_formatting.add(rng, ColorScaleRule(start_type="min", start_color=lo, mid_type="percentile", mid_value=50, mid_color="FFFFFF", end_type="max", end_color=hi))
    ws.column_dimensions["A"].width = 52
    for j in range(2, len(t.columns) + 2):
        ws.column_dimensions[get_column_letter(j)].width = 9.5
    ws.row_dimensions[r0 + 1].height = 30
    ws.freeze_panes = ws.cell(r0 + 2, 2)


ALL = L[L.기간 == "전체 21.01~26.03"]
RONE = ALL[~ALL.실험.str.startswith("Y")]
YR = ALL[ALL.실험.str.startswith("Y")]
xl = os.path.join(EXP, "out", "03_서브실험_성적표.xlsx")
with pd.ExcelWriter(xl, engine="openpyxl") as xw:
    ws = xw.book.create_sheet("읽는법")
    lines = ["서브 실험 성적표 (F_v6, 2026-12-04)", "",
             "공통: 최종 모형(final-model-v4) 코드를 그대로 이 PC에서 실행. 4년 학습창, 6개월 뒤 예측, 평가 결정월 2021-01~2026-03 (1,071건 = 63개월 × 17개 시도).",
             "Y = 부동산원 월세통합지수 6개월 변화율. 급등 ≥ +1%, 급락 ≤ −1% (Y=실거래 시트는 ±3.3%).",
             "기준(노란 줄, S00) = 중간발표 입력: 경제변수 47개 (중간발표 정책 = V078 LTV·DSTI 규제변경 12개월 합 포함). 다른 실험은 모두 기준에서 이름에 적힌 열만 넣거나(+) 뺀(−) 것. 예: S01 = 기준 + 실거래 X 3열.",
             "",
             "모형", "  0예측·AR·단순추세(6×직전 1개월 변화)·기준율 = 비교용 단순 기준", "  Ridge·Logit = 선형, RF·ET·XGB = 트리",
             "  E1 = RF·ET·XGB 평균 (확률도 평균), E2 = 0.5·E1 + 0.5·단순추세, E3 = 최근 12개월 성적으로 가중(ensemble_eval)", "",
             "지표 (↓ = 작을수록 좋음, 나머지는 클수록 좋음)", "  MAE·RMSE: 6개월 변화율 오차(%p). 방향 적중률: 오름/내림 부호를 맞힌 비율",
             "  PR-AUC: 사건을 위로 올려 세우는 능력(사건이 드물 때 중요). ROC-AUC: 순위 전체 능력",
             "  F1·정밀도·재현율: 확률이 학습창 기준율 이상이면 경보로 보고 계산. 경보 비율 = 경보를 울린 비율",
             "  Brier: 확률 오차 제곱 평균. BSS = 1 − Brier/기준율 Brier (0보다 크면 기준율보다 나음)", "",
             "색: 열마다 좋은 쪽 초록, 나쁜 쪽 빨강. '기준대비_차이' 시트는 기준과의 차이(초록 = 좋아짐).",
             "기간별 시트: 상승기·하락기·재상승기로 나눈 같은 표(긴 형식).",
             "유의미한 개선 = 난수만 바꿔 다시 돌렸을 때의 차이(±2σ: 급락 PR-AUC ±0.014, F1 ±0.024, 변화율 MAE ±0.008, 11/29 재실행 4회)보다 크게 좋아진 것. 그보다 작으면 '유의미한 차이 없음'."]
    for i, s in enumerate(lines, 1):
        ws.cell(i, 1, s).font = Font(bold=(i == 1), size=14 if i == 1 else 11)
    ws.column_dimensions["A"].width = 140
    for task, sheet, note in (("변화율", "변화율", "6개월 변화율 예측 — MAE·RMSE·방향 적중률"),
                              ("급등", "급등", "급등(6개월 +1% 이상) 경보"), ("급락", "급락", "급락(6개월 −1% 이하) 경보")):
        t = wide(RONE, task)
        write(xw.book.create_sheet(sheet), t, f"{sheet} — 모든 모형 × 모든 지표", note)
    rows = []
    for task in ("변화율", "급등", "급락"):
        t = wide(RONE, task)
        d = t - t.loc[BASE]
        d.columns = pd.MultiIndex.from_tuples([(f"{task} · {m}", k) for m, k in d.columns])
        rows.append(d)
    D = pd.concat(rows, axis=1).drop(index=BASE)
    keep = [c for c in D.columns if c[1] not in ("사건 수", "사건 비율")]
    D = D[keep]
    write(xw.book.create_sheet("기준대비_차이"), D, "기준(중간발표) 대비 차이 — 오차는 −가 좋아짐, 나머지는 +가 좋아짐", "같은 모형끼리 뺌 (예: S01의 XGB − 기준의 XGB)", diff=True)
    P = L[~L.실험.str.startswith("Y")].pivot_table(index=["과제", "모형", "지표", "기간"], columns="실험", values="값", sort=False)
    P = P[[n for n in NAME.values() if n in P.columns]]
    P.round(4).to_excel(xw, sheet_name="기간별")
    xw.sheets["기간별"].column_dimensions["A"].width = 10
    xw.sheets["기간별"].freeze_panes = "E2"
    if len(YR):
        for task, sheet in (("변화율", "Y실거래_변화율"), ("급등", "Y실거래_급등"), ("급락", "Y실거래_급락")):
            t = wide(YR, task)
            write(xw.book.create_sheet(sheet), t, f"Y = 실거래 월세지수 — {task}", "급등·급락 기준 ±3.3% (평가 전 평균 + 1 표준편차), 평가 2021-01~2026-02")
print("저장:", xl)
pd.set_option("display.width", 250)
for task, k in (("변화율", ["MAE"]), ("급등", ["PR-AUC", "F1"]), ("급락", ["PR-AUC", "F1"])):
    t = wide(RONE, task)
    print(task, "\n", t.loc[:, [c for c in t.columns if c[1] in k]].round(3).to_string())
