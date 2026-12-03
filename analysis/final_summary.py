# -*- coding: utf-8 -*-
"""
최종 결과 3종 요약표 — 앙상블 요약·예측과 SHAP 출력에서 표를 모아 CSV 와 마크다운 조각으로 쓴다.
  ① _final1_실거래정책        : 47개 + 실거래 지수(t−1) 1·3·6개월 변화 + 정책기조지수(통합, 강도 v4) → Y = 부동산원 월세지수
  ② _v3_rtmsin                : 47개 + 실거래 지수(t−1)                                          → Y = 부동산원
  ③ _final3_정책_Y실거래      : 47개 + 정책기조지수(통합, 강도 v4)                                 → Y = 실거래 지수(±3.6%)
  ③기준 _v3_rtmsT_Y실거래_정책없음 : ③ 에서 정책기조지수만 뺀 것 (③ 의 정책 효과 비교용)
출력  analysis/output/최종결과/성적표.csv, 비교_부트스트랩.csv, SHAP_상위10.csv, SHAP_주목변수.csv, 요약.md
"""
import os, numpy as np, pandas as pd
O = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis", "output")
OUT = os.path.join(O, "최종결과_v5"); os.makedirs(OUT, exist_ok=True)
RUNS = {"①": "_final1_TH", "②": "_final2_TH", "③": "_final3_TH", "③기준": "_final3base_TH",
        "①B32": "_final1_TH_B32", "②B32": "_final2_TH_B32", "③B32": "_final3_TH_B32", "②(이전 지수)": "_v3_rtmsin", "10차": "_10base"}
DESC = {"①": "실거래+정책 → Y 부동산원", "②": "실거래만 → Y 부동산원", "③": "정책 → Y 실거래 지수", "③기준": "정책 없음 → Y 실거래 지수",
        "①B32": "① 변수 32개", "②B32": "② 변수 32개", "③B32": "③ 변수 32개", "②(이전 지수)": "② 전 기간 추정 실거래 지수(참고)", "10차": "중간발표 모형(경제변수 47개만) 재실행"}


def ens(tag, W, kind):
    """평가 2021-01~2026-03 으로 맞춘 앙상블 출력. 실거래 타깃은 정답이 한 달 더 있어 _to202603 폴더(--end 2026-03)를 쓴다"""
    for d in (f"앙상블{tag}_from202101_to202603", f"앙상블{tag}_from202101"):
        p = os.path.join(O, d, f"{kind}_h6_W{W}.csv")
        if os.path.exists(p):
            x = pd.read_csv(p, encoding="utf-8-sig")
            return x[x.t <= "2026-03"] if "t" in x.columns else x
    return None


def boot(d, n=2000, b=6, seed=0):
    x = d.values; rng = np.random.default_rng(seed); nb = int(np.ceil(len(x) / b)); st = np.arange(0, len(x) - b + 1)
    m = [x[np.concatenate([np.arange(s, s + b) for s in rng.choice(st, nb)])[:len(x)]].mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


def main():
    rows = []
    for k, tag in RUNS.items():
        for W in (4, 5):
            s = ens(tag, W, "요약")
            if s is None: continue
            g = lambda t, m, c: float(s[(s.task == t) & (s.model == m)][c].iloc[0]) if ((s.task == t) & (s.model == m)).any() else np.nan
            rows.append({"결과": k, "구성": DESC[k], "W": W, "N": int(g("reg", "E2_트리+추세", "N")),
                         "MAE_AR": g("reg", "AR(Ridge)", "MAE"), "MAE_단순추세": g("reg", "Mom1(h×past1)", "MAE"), "MAE_RF": g("reg", "RF", "MAE"),
                         "MAE_ET": g("reg", "ET", "MAE"), "MAE_XGB": g("reg", "XGB", "MAE"), "MAE_E1": g("reg", "E1_트리동일가중", "MAE"),
                         "MAE_E2": g("reg", "E2_트리+추세", "MAE"),
                         "급등_사건수": g("up", "E1_트리동일가중", "n_pos"), "급등_PRAUC_AR": g("up", "AR(Logit)", "PR_AUC"), "급등_PRAUC_E1": g("up", "E1_트리동일가중", "PR_AUC"),
                         "급등_BSS_E1": g("up", "E1_트리동일가중", "BSS"), "급등_기준율": g("up", "Clim", "PR_AUC"),
                         "급락_사건수": g("dn", "E1_트리동일가중", "n_pos"), "급락_PRAUC_AR": g("dn", "AR(Logit)", "PR_AUC"), "급락_PRAUC_E1": g("dn", "E1_트리동일가중", "PR_AUC"),
                         "급락_BSS_E1": g("dn", "E1_트리동일가중", "BSS"), "급락_기준율": g("dn", "Clim", "PR_AUC")})
    T = pd.DataFrame(rows); T.round(4).to_csv(os.path.join(OUT, "성적표.csv"), index=False, encoding="utf-8-sig")
    # 비교: 같은 타깃끼리 E2(부동산원)·E1(실거래) 월별 MAE 차이, 그리고 각 결과의 최종 결합 vs AR
    comp = []
    pairs = [("①", "②", "E2_트리+추세"), ("③", "③기준", "E1_트리동일가중"), ("①B32", "①", "E2_트리+추세"), ("②B32", "②", "E2_트리+추세"),
             ("③B32", "③", "E1_트리동일가중"), ("②", "②(이전 지수)", "E2_트리+추세"),
             ("①", "10차", "E2_트리+추세"), ("②", "10차", "E2_트리+추세"), ("①B32", "10차", "E2_트리+추세")]
    for W in (4, 5):
        P = {k: ens(t, W, "앙상블예측") for k, t in RUNS.items()}
        for a, b, col in pairs:
            if P[a] is None or P[b] is None: continue
            m = P[a].merge(P[b], on=["t", "region"], suffixes=("_a", "_b"))
            d = ((m[f"{col}_a"] - m.y_a).abs() - (m[f"{col}_b"] - m.y_b).abs()).groupby(m.t).mean()
            lo, hi = boot(d); comp.append(dict(W=W, 비교=f"{a} − {b}", 모형=col, 월평균MAE차=d.mean(), 하한95=lo, 상한95=hi, 개선달비율=(d < 0).mean(), n개월=len(d)))
        for k in ("①", "②", "③", "③기준", "①B32", "②B32", "③B32", "10차"):
            if P.get(k) is None: continue
            p = P[k]
            for col in ("E2_트리+추세", "E1_트리동일가중"):
                d = ((p[col] - p.y).abs() - (p["AR(Ridge)"] - p.y).abs()).groupby(p.t).mean()
                lo, hi = boot(d); comp.append(dict(W=W, 비교=f"{k} 안: {col.split('_')[0]} − AR", 모형=col, 월평균MAE차=d.mean(), 하한95=lo, 상한95=hi, 개선달비율=(d < 0).mean(), n개월=len(d)))
    C = pd.DataFrame(comp); C.round(4).to_csv(os.path.join(OUT, "비교_부트스트랩.csv"), index=False, encoding="utf-8-sig")
    # 분류: 월별 Brier 점수 차이(E1 확률, 낮을수록 좋음)
    cb = []
    for W in (4, 5):
        P = {k: ens(t, W, "앙상블예측") for k, t in RUNS.items()}
        for a, b in [("①", "②"), ("③", "③기준"), ("①B32", "①"), ("②B32", "②"), ("③B32", "③"), ("①", "10차"), ("②", "10차"), ("①B32", "10차")]:
            if P.get(a) is None or P.get(b) is None: continue
            m = P[a].merge(P[b], on=["t", "region"], suffixes=("_a", "_b"))
            for ev in ("up", "dn"):
                d = (((m[f"P{ev}_E1_a"] - m[f"y_{ev}_a"]) ** 2) - ((m[f"P{ev}_E1_b"] - m[f"y_{ev}_b"]) ** 2)).groupby(m.t).mean()
                lo, hi = boot(d); cb.append(dict(W=W, 비교=f"{a} − {b}", 과제=ev, 월평균Brier차=d.mean(), 하한95=lo, 상한95=hi, 개선달비율=(d < 0).mean()))
    CB = pd.DataFrame(cb); CB.round(4).to_csv(os.path.join(OUT, "비교_부트스트랩_분류Brier.csv"), index=False, encoding="utf-8-sig")
    print(CB.round(4).to_string(index=False))
    # SHAP
    top, focus = [], []
    for k, tag in [(k, RUNS[k]) for k in ("①", "②", "③")]:
        d = os.path.join(O, f"SHAP{tag}_W4")
        if not os.path.exists(os.path.join(d, "중요도_순위.csv")): continue
        R = pd.read_csv(os.path.join(d, "중요도_순위.csv"), encoding="utf-8-sig")
        for task, g in R.groupby("과제"):
            top.append(dict(결과=k, 과제=task, 상위10=", ".join(f"{f.split('_')[0] if f.startswith('V') else f}({s:.1f}%)" for f, s in zip(g.head(10)["특성"], g.head(10)["비중%"]))))
            for _, r in g[g["특성"].str.startswith(("V090", "V091", "V092", "RTMS_"))].iterrows():
                focus.append(dict(결과=k, 과제=task, 특성=r["특성"], 순위=int(r["순위"]), 특성수=len(g), 비중=round(r["비중%"], 2), 평균SHAP부호=r["평균SHAP(부호)"]))
    # 방향: 특성 값과 그 SHAP 의 상관(+ = 값이 클수록 예측을 올림). 평균 SHAP 은 정의상 0 근처라 방향을 못 보여 준다
    VALS = {"①": "모형입력표_10차_final1_TH.csv", "②": "모형입력표_10차_final2_TH.csv", "③": "모형입력표_10차_final3_TH.csv"}
    FILES = {"reg": "shap_E2_reg.csv", "reg_tree": "shap_E1_reg.csv", "up": "shap_E1_up.csv", "dn": "shap_E1_dn.csv"}
    dirs = []
    for k, vf in VALS.items():
        d = os.path.join(O, f"SHAP{RUNS[k]}_W4")
        if not os.path.exists(os.path.join(d, "중요도_순위.csv")): continue
        V = pd.read_csv(os.path.join(O, vf), encoding="utf-8-sig")
        R = pd.read_csv(os.path.join(d, "중요도_순위.csv"), encoding="utf-8-sig")
        for task, fn in FILES.items():
            if not os.path.exists(os.path.join(d, fn)): continue
            S = pd.read_csv(os.path.join(d, fn), encoding="utf-8-sig")
            M = S[["결정월", "region"]].merge(V, left_on=["결정월", "region"], right_on=["결정월", "region"], how="left")
            r = R[R["과제"] == task]
            keep = list(r.head(15)["특성"]) + [f for f in r["특성"] if f.startswith(("V090", "V091", "V092", "RTMS_"))]
            for f in dict.fromkeys(keep):
                if f.startswith("R_") or f not in M.columns: continue
                x, s = M[f].values, S[f].values; ok = ~np.isnan(x)
                c = np.corrcoef(x[ok], s[ok])[0, 1] if ok.sum() > 10 and np.std(x[ok]) > 0 else np.nan
                rr = r[r["특성"] == f].iloc[0]
                dirs.append(dict(결과=k, 과제=task, 특성=f, 순위=int(rr["순위"]), 비중=round(rr["비중%"], 2), 값_SHAP_상관=round(c, 2),
                                 방향=("값↑ → 예측↑" if c > 0.3 else "값↑ → 예측↓" if c < -0.3 else "일정치 않음")))
    pd.DataFrame(dirs).to_csv(os.path.join(OUT, "SHAP_방향.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(top).to_csv(os.path.join(OUT, "SHAP_상위10.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(focus).to_csv(os.path.join(OUT, "SHAP_주목변수.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(T.round(3).to_string(index=False)); print(C.round(4).to_string(index=False))
    print(pd.DataFrame(top).to_string(index=False)); print(pd.DataFrame(focus).to_string(index=False))


if __name__ == "__main__":
    main()
