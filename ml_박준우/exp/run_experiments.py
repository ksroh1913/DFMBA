# -*- coding: utf-8 -*-
"""
[실험 판] main 의 분류 모형(ml/run_baseline.py)을 기준으로, 변수·모형을 바꾼 실험이 나아지는지 확인한다

기준과 실험은 같은 판에서 돈다: 같은 엑셀, 같은 목표(6개월 방향·급등·급락), 같은 임계값 규칙,
같은 시간순 확장 창(시험연도 2021~2025, 학습 = 결정월 <= (Y-1)년 7월), 같은 채점(ml/run_baseline.py 의 score).
실험이 바꿀 수 있는 것은 설명변수와 모형뿐이다. 실험 정의는 experiments.py 한 곳에 있다.

  python ml_박준우/exp/run_experiments.py                      # experiments.py 의 모든 실험 + 비교표
  python ml_박준우/exp/run_experiments.py 기준 E01_실거래추가   # 고른 실험만 (기준은 늘 같이 돈다)
  python ml_박준우/exp/run_experiments.py --compare-only        # 저장된 결과로 비교표만 다시
  python ml_박준우/exp/run_experiments.py --xlsx 데이터취합_전처리_20261002.xlsx --out <폴더>

출력 (ml_박준우/output/exp/)
  <실험>/결과_요약.csv · 결과_fold별.csv · 예측값.csv · 사용변수.csv   ml/output 과 같은 형식
  비교표.csv   실험 x 패널 x 과제 x 묶음 x 모형 별 기준 대비 차이 (2021~2025)
"""
import argparse
import contextlib
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(os.path.dirname(HERE), "output", "exp")
CACHE = os.path.join(os.path.dirname(HERE), "_cache")
REF = "기준"
SPAN = "2021~2025"          # 비교표의 시험 구간
OVERRIDABLE = ("EXCLUDE", "PRICE_HISTORY", "MAX_MISSING", "RATE_TOKENS", "FLOW_IDS")  # 목표·검증은 못 바꾼다

warnings.filterwarnings("ignore")


def load_baseline():
    """ml/run_baseline.py 를 모듈로 읽는다 (main() 은 돌리지 않는다)."""
    spec = importlib.util.spec_from_file_location("run_baseline", os.path.join(BASE, "ml", "run_baseline.py"))
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    return rb


rb = load_baseline()
sys.path.insert(0, HERE)
from experiments import EXPERIMENTS  # noqa: E402


@contextlib.contextmanager
def overrides(values):
    """engineer() 가 읽는 run_baseline 전역값을 실험 동안만 바꾼다."""
    bad = set(values) - set(OVERRIDABLE)
    if bad:
        raise SystemExit(f"설정에서 바꿀 수 없는 값: {sorted(bad)} (바꿀 수 있는 값: {OVERRIDABLE})")
    old = {k: getattr(rb, k) for k in values}
    for k, v in values.items():
        setattr(rb, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(rb, k, v)


def read_sheet(xlsx, sheet):
    """엑셀 시트 읽기는 느려서 파일 수정 시각 기준으로 캐시한다."""
    os.makedirs(CACHE, exist_ok=True)
    stamp = f"{os.path.basename(xlsx)}_{int(os.path.getmtime(xlsx))}_{sheet}".replace("(", "").replace(")", "")
    path = os.path.join(CACHE, stamp + ".pkl")
    if os.path.exists(path):
        return pd.read_pickle(path)
    raw = pd.read_excel(xlsx, sheet_name=sheet)
    raw.to_pickle(path)
    return raw


def build(exp, raw, ycol):
    """기준과 같은 가공 → 실험의 변수 추가·빼기 → 기준과 같은 행·결측 필터. 반환: (표, M1 열, M2 열, 제외 열)"""
    with overrides(exp.get("설정", {})):
        d, m1, m2 = rb.engineer(raw, ycol)
        max_missing = rb.MAX_MISSING
    if exp.get("추가"):
        src = raw.sort_values(["region", "month"])
        for name, s in exp["추가"](src, d).items():
            d[name] = s.reindex(d.index)
            m2.append(name)
    drop = tuple(exp.get("빼기", ()))
    if drop:
        m1 = [c for c in m1 if not any(t in c for t in drop)]
        m2 = [c for c in m2 if not any(t in c for t in drop)]
    d = d[d[["g", "U", "D"]].notna().all(axis=1) & d[m1].notna().all(axis=1)].reset_index(drop=True)
    miss = d[m2].isna().mean()
    kept = [c for c in m2 if miss[c] <= max_missing and d[c].nunique() > 1]
    return d, m1, kept, sorted(set(m2) - set(kept))


def run_panel(exp, name, sheet, ycol, xlsx):
    """ml/run_baseline.py 의 run_panel 과 같은 학습·예측 (SHAP 은 뺐다)."""
    d, m1, m2, dropped = build(exp, read_sheet(xlsx, sheet), ycol)
    regions = pd.get_dummies(d["region"], prefix="지역").astype(float)
    sets = {"M1": m1, "M2": m2, "M3": m1 + m2}
    sets = {k: v for k, v in sets.items() if k in exp.get("묶음", ("M1", "M2", "M3")) and v}
    makers = exp.get("모형") or rb.models()
    preds = []
    for yr in rb.TEST_YEARS:
        tr = d[d.month <= (yr - 1) * 100 + 7]
        te = d[(d.month >= yr * 100 + 1) & (d.month <= yr * 100 + 12)]
        if te.empty:
            continue
        th = rb.thresholds(tr)
        ytr, utr, dtr = rb.labels(tr, th)
        yte, ute, dte = rb.labels(te, th)
        base_p = {"방향": pd.Series(ytr).value_counts(normalize=True), "급등": utr.mean(), "급락": dtr.mean()}
        for setname, cols in sets.items():
            Xtr = pd.concat([tr[cols], regions.loc[tr.index]], axis=1).values
            Xte = pd.concat([te[cols], regions.loc[te.index]], axis=1).values
            for mname, mk in makers.items():
                for task, (a, b) in {"방향": (ytr, yte), "급등": (utr, ute), "급락": (dtr, dte)}.items():
                    if len(np.unique(a)) < 2:
                        continue
                    m = mk().fit(Xtr, a)
                    p = m.predict_proba(Xte)
                    rec = pd.DataFrame({"패널": name, "시험연도": yr, "변수": setname, "모형": mname, "과제": task,
                                        "region": te.region.values, "month": te.month.values, "정답": b})
                    for i, c in enumerate(m.classes_):
                        rec[f"p_{c}"] = p[:, i]
                    preds.append(rec)
        for task, b in {"방향": yte, "급등": ute, "급락": dte}.items():
            rec = pd.DataFrame({"패널": name, "시험연도": yr, "변수": "-", "모형": "기준(학습빈도)", "과제": task,
                                "region": te.region.values, "month": te.month.values, "정답": b})
            if task == "방향":
                for c in ("보합", "상승", "하락"):
                    rec[f"p_{c}"] = base_p["방향"].get(c, 0)
            else:
                rec["p_0"], rec["p_1"] = 1 - base_p[task], base_p[task]
            preds.append(rec)
    used = [{"패널": name, "변수": c, "묶음": "M1" if c in m1 else "M2"} for c in m1 + m2]
    return pd.concat(preds, ignore_index=True), used, dropped


def summarize(P):
    """ml/run_baseline.py 의 summarize 와 같은 계산. AUC 는 연도별 AUC 의 평균(주 지표)."""
    keys = ["패널", "과제", "변수", "모형"]
    fold = pd.DataFrame([{**dict(zip(keys + ["시험연도"], k)), **rb.score(g).to_dict()}
                         for k, g in P.groupby(keys + ["시험연도"])])
    rows = []
    for span, lo, hi in (("2021~2023(설계안)", 2021, 2023), ("2021~2025", 2021, 2025)):
        sub = P[(P["시험연도"] >= lo) & (P["시험연도"] <= hi)]
        f = fold[(fold["시험연도"] >= lo) & (fold["시험연도"] <= hi)]
        for k, g in sub.groupby(keys):
            ff = f
            for kk, vv in zip(keys, k):
                ff = ff[ff[kk] == vv]
            pooled = rb.score(g)
            rec = {**dict(zip(keys, k)), "시험구간": span, "시험행수": len(g),
                   "AUC": ff["AUC"].mean(), "AUC_연도최저": ff["AUC"].min(), "AUC_연도최고": ff["AUC"].max(),
                   "통합AUC": pooled["AUC"], "로그손실": ff["로그손실"].mean()}
            if k[1] == "방향":
                rec["정확도"] = ff["정확도"].mean()
            else:
                rec["PR-AUC"] = ff["PR-AUC"].mean()
                rec["사건비율"] = pooled["사건비율"]
            rows.append(rec)
    return pd.DataFrame(rows), fold


def run(exp_name, xlsx, out):
    exp = EXPERIMENTS[exp_name]
    t0 = time.time()
    allp, used, notes = [], [], []
    for name, (sheet, ycol) in rb.PANELS.items():
        p, u, dropped = run_panel(exp, name, sheet, ycol, xlsx)
        allp.append(p)
        used += u
        notes.append({"패널": name, "제외변수": "; ".join(dropped)})
    P = pd.concat(allp, ignore_index=True)
    summ, fold = summarize(P)
    folder = os.path.join(out, exp_name)
    os.makedirs(folder, exist_ok=True)
    P.to_csv(os.path.join(folder, "예측값.csv"), index=False, encoding="utf-8-sig")
    summ.to_csv(os.path.join(folder, "결과_요약.csv"), index=False, encoding="utf-8-sig")
    fold.to_csv(os.path.join(folder, "결과_fold별.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(used).to_csv(os.path.join(folder, "사용변수.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(notes).to_csv(os.path.join(folder, "제외변수.csv"), index=False, encoding="utf-8-sig")
    print(f"  {exp_name}: {time.time() - t0:.0f}초, 변수 " +
          ", ".join(f"{n} {sum(1 for r in used if r['패널'] == n)}개" for n in rb.PANELS))


def compare(out):
    """기준 대비 표. 같은 묶음·모형이 기준에 있으면 그것과, 없으면(새 모형) 같은 묶음에서 기준 AUC 가 가장 높은 모형과 비교."""
    keys = ["패널", "과제", "변수", "모형"]
    ref_s = pd.read_csv(os.path.join(out, REF, "결과_요약.csv"))
    ref_f = pd.read_csv(os.path.join(out, REF, "결과_fold별.csv"))
    ref_s = ref_s[ref_s["시험구간"] == SPAN]
    rows = []
    for exp_name in EXPERIMENTS:
        if exp_name == REF or not os.path.exists(os.path.join(out, exp_name, "결과_요약.csv")):
            continue
        s = pd.read_csv(os.path.join(out, exp_name, "결과_요약.csv"))
        f = pd.read_csv(os.path.join(out, exp_name, "결과_fold별.csv"))
        for _, r in s[(s["시험구간"] == SPAN) & (s["모형"] != "기준(학습빈도)")].iterrows():
            same = ref_s[(ref_s[keys] == r[keys]).all(axis=1)]
            if same.empty:
                pool = ref_s[(ref_s["패널"] == r["패널"]) & (ref_s["과제"] == r["과제"]) & (ref_s["변수"] == r["변수"])]
                if pool.empty:
                    continue
                same = pool.loc[[pool["AUC"].idxmax()]]
            b = same.iloc[0]
            ey = f[(f[keys] == r[keys]).all(axis=1)].set_index("시험연도")["AUC"]
            by = ref_f[(ref_f[keys] == b[keys]).all(axis=1)].set_index("시험연도")["AUC"]
            yrs = [y for y in ey.index if y in by.index and 2021 <= y <= 2025 and pd.notna(ey[y]) and pd.notna(by[y])]
            win = sum(ey[y] > by[y] for y in yrs)
            rec = {"실험": exp_name, **r[keys].to_dict(), "비교기준": f"{b['변수']}·{b['모형']}",
                   "AUC": r["AUC"], "기준AUC": b["AUC"], "AUC차": r["AUC"] - b["AUC"],
                   "로그손실": r["로그손실"], "로그손실차": r["로그손실"] - b["로그손실"],
                   "AUC_나은연도": f"{win}/{len(yrs)}"}
            if r["과제"] != "방향":
                rec["PR-AUC차"] = r["PR-AUC"] - b["PR-AUC"]
            # 판정: 평균 AUC 가 0.01 넘게 오르고 5개 연도 중 4개 이상에서 나아야 '개선'
            rec["판정"] = ("개선" if rec["AUC차"] > 0.01 and win >= 4 else
                         "악화" if rec["AUC차"] < -0.01 and win <= 1 else "비슷")
            rows.append(rec)
    if not rows:
        print("비교할 실험 결과가 없습니다.")
        return
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(out, "비교표.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    show = ["실험", "패널", "과제", "변수", "모형", "비교기준", "AUC", "AUC차", "로그손실차", "AUC_나은연도", "판정"]
    print(f"\n[기준 대비, {SPAN}] 판정: 평균 AUC +0.01 초과이고 5개 연도 중 4개 이상 개선 = 개선")
    print(T[show].round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="돌릴 실험 이름 (비우면 전부)")
    ap.add_argument("--xlsx", help="전처리 엑셀 (기본: 가장 최근 데이터취합_전처리_*.xlsx)")
    ap.add_argument("--out", default=OUT, help=f"결과 폴더 (기본 {OUT})")
    ap.add_argument("--compare-only", action="store_true")
    args = ap.parse_args()
    if not args.compare_only:
        xlsx = os.path.join(BASE, args.xlsx) if args.xlsx and not os.path.isabs(args.xlsx) else (args.xlsx or rb.latest_xlsx())
        names = args.names or list(EXPERIMENTS)
        unknown = [n for n in names if n not in EXPERIMENTS]
        if unknown:
            raise SystemExit(f"experiments.py 에 없는 실험: {unknown}")
        if REF not in names:
            names = [REF] + names
        print(f"입력: {os.path.basename(xlsx)} → {args.out}")
        for n in names:
            run(n, xlsx, args.out)
    compare(args.out)


if __name__ == "__main__":
    main()
