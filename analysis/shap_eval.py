# -*- coding: utf-8 -*-
"""
최종 모형 SHAP 분석 — 평가기간 매달의 학습 모형으로 그 달 17개 시도 예측을 설명한다(표본 밖 설명).

무엇을 쓰나: Interventional TreeSHAP (shap.TreeExplainer, feature_perturbation="interventional")
  - 트리 모형(RF·ET·XGB)에 대해 근사 없이 정확한 Shapley 값을 계산한다(KernelSHAP 같은 표본 근사 오차가 없음).
  - '변수를 뺀다' = 그 달 학습창에서 뽑은 배경 표본 100행의 값으로 바꿔 넣는다. 모형이 실제로 쓴 함수 그대로를 설명한다.
  - 분류 모형은 확률(0~1) 단위로 계산한다(XGB 도 model_output="probability"). 그래서 E1(트리 3종 확률 평균)의 SHAP = 세 모형 SHAP 의 평균이 정확히 성립한다.
    경로 의존(path-dependent) TreeSHAP 은 XGB 를 로그오즈 단위로만 설명할 수 있어 확률 평균인 E1 에 더할 수 없다.
  - 회귀 E2 = 0.5·E1 + 0.5·(6×past1) 이므로 E2 의 SHAP = 0.5·E1 SHAP + 0.5·6·(past1 − 배경 평균 past1) (선형항의 Shapley 값은 정확히 이 값).
학습·예측은 rolling_models.py 와 같은 함수(models_for, load)·같은 시드로 다시 적합하고, 예측값이 저장된 predictions_h6.csv 와 같은지 확인한다.
결측은 모형과 같이 학습창 중앙값으로 채운 뒤의 입력을 설명한다.

실행  python analysis/shap_eval.py --tag _final1_실거래정책 --values <입력표> [--W 4] [--start 2021-01] [--end 2026-03]   (Y=실거래면 THR_UP/THR_DN 환경변수)
출력  analysis/output/SHAP<tag>_W<W>/
      shap_E2_reg.csv(변화율 최종 E2), shap_E1_reg.csv(변화율 트리 평균), shap_E1_up.csv, shap_E1_dn.csv  (행 = 결정월·시도, 열 = 특성, 값 = SHAP; base·pred 열 포함)
      과제 표기: reg = E2 변화율, reg_tree = E1 변화율(트리 3종 평균, 단순추세 제외), up/dn = E1 급등·급락 확률
      shap_모형별_중요도.csv (RF·ET·XGB·E1/E2 × 과제별 평균 |SHAP|), 중요도_순위.csv, 동인별_중요도.csv, 연도별_중요도.csv, 점검.csv
"""
import argparse, json, os, sys, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rolling_models as RM   # noqa: E402
import shap   # noqa: E402

BG_N = 100
H = 6


def driver_map(feats, log_path):
    """특성 → 동인(결정 로그의 ①~⑥) · 이름 정리"""
    lg = pd.read_csv(log_path, encoding="utf-8-sig") if os.path.exists(log_path) else pd.DataFrame(columns=["ID", "동인"])
    dm = dict(zip(lg["ID"], lg["동인"]))
    out = {}
    for f in feats:
        k = f.split("_")[0]
        if f in ("past1", "past3", "past6"):
            out[f] = "자기 추세(타깃 과거 변화)"
        elif f.startswith("R_"):
            out[f] = "지역 고정효과"
        elif f.startswith("RTMS_"):
            out[f] = "실거래 지수(t−1)"
        elif k in ("V090", "V091", "V092", "V093"):
            out[f] = "정책기조지수"
        else:
            out[f] = str(dm.get(k, "기타"))
    canon = {}
    for f, g in out.items():                       # 결정 로그 표기 차이(예: '거시·경기' vs '거시경기') 통일
        key = g.replace("·", "").replace(" ", "")
        out[f] = canon.setdefault(key, g)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--values", required=True)
    ap.add_argument("--W", type=int, default=4); ap.add_argument("--start", default="2021-01"); ap.add_argument("--end", default="2026-03")
    ap.add_argument("--log", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "전처리결정로그_10차.csv"))
    a = ap.parse_args()
    out = os.path.join(RM.BASE, "analysis", "output", f"SHAP{a.tag}_W{a.W}"); os.makedirs(out, exist_ok=True)
    saved = pd.read_csv(os.path.join(RM.BASE, "analysis", "output", f"모형결과_10차{a.tag}", "predictions_h6.csv"), encoding="utf-8-sig")
    saved = saved[(saved.W == a.W)]
    df, X, feats, expl = RM.load(None, a.values)
    F = feats["full"]
    y_all = df[f"G{H}"]
    has_y = sorted(df.loc[y_all.notna(), "결정월"].unique()); y0 = has_y[0]
    t_W = RM.first_full(H, a.W, y0)
    months = [m for m in has_y if m >= max(t_W, pd.Period(a.start, "M")) and m <= pd.Period(a.end, "M")]
    reg_m = RM.models_for("reg", False); clf_m = RM.models_for("clf", False)
    rng = np.random.default_rng(0)
    rec = {"reg": [], "reg_tree": [], "up": [], "dn": []}; per_model = []; checks = []
    t0 = time.time()
    for i, t in enumerate(months):
        te = (df["결정월"] == t).values
        s_hi = t - H; s_lo = s_hi - 12 * a.W + 1
        tr_mask = ((df["결정월"] >= s_lo) & (df["결정월"] <= s_hi)).values & y_all.notna().values
        tr = df.loc[df.index[tr_mask]].sort_values(["결정월", "region"]).index
        Xtr, Xte = X.loc[tr, F].values, X.loc[te, F].values
        regions = df.loc[te, "region"].values
        bg_idx = rng.choice(len(tr), size=min(BG_N, len(tr)), replace=False)
        sv = saved[saved.t == str(t)]
        tasks = [("reg", y_all.loc[tr].values, reg_m)]
        for ev, yb in (("up", (y_all >= RM.THR_UP)), ("dn", (y_all <= RM.THR_DN))):
            ybt = yb.loc[tr].values.astype(int)
            if ybt.sum() < RM.MIN_POS or (len(ybt) - ybt.sum()) < RM.MIN_POS:
                checks.append(dict(t=str(t), task=ev, note="양성 부족 → 기후값 대체, SHAP 없음")); continue
            tasks.append((ev, ybt, clf_m))
        for task, ytr, mods in tasks:
            S, B, P = {}, {}, {}
            for nm in ("RF", "ET", "XGB"):
                fs, mk = mods[nm]
                pipe = mk().fit(Xtr, ytr)
                imp, est = pipe.steps[0][1], pipe.steps[-1][1]
                Xtr_i, Xte_i = imp.transform(Xtr), imp.transform(Xte)
                bg = Xtr_i[bg_idx]
                if task == "reg":
                    ex = shap.TreeExplainer(est, data=bg, feature_perturbation="interventional", model_output="raw")
                    s = ex.shap_values(Xte_i, check_additivity=False); base = float(np.ravel(ex.expected_value)[0])
                    p = pipe.predict(Xte)
                else:
                    ex = shap.TreeExplainer(est, data=bg, feature_perturbation="interventional", model_output="probability")
                    s = ex.shap_values(Xte_i, check_additivity=False)
                    if isinstance(s, list): s = s[1]
                    if s.ndim == 3: s = s[:, :, 1]
                    ev_ = np.ravel(ex.expected_value); base = float(ev_[1] if len(ev_) > 1 else ev_[0])
                    p = pipe.predict_proba(Xte)[:, 1]
                S[nm], B[nm], P[nm] = s, base, p
                # 저장된 예측과 같은지, SHAP 합 = 예측인지
                q = sv[(sv.task == task) & (sv.model == nm)].set_index("region").reindex(regions)["pred"].values
                checks.append(dict(t=str(t), task=task, model=nm, 저장예측과_최대차=float(np.nanmax(np.abs(q - p))) if len(q) else np.nan,
                                   SHAP합_예측_최대차=float(np.max(np.abs(s.sum(1) + base - p)))))
                per_model.append(pd.DataFrame(np.abs(s), columns=F).mean().rename(f"{task}|{nm}"))
            sE = (S["RF"] + S["ET"] + S["XGB"]) / 3; bE = (B["RF"] + B["ET"] + B["XGB"]) / 3; pE = (P["RF"] + P["ET"] + P["XGB"]) / 3
            if task == "reg":
                d1 = pd.DataFrame(sE, columns=F); d1.insert(0, "pred", pE); d1.insert(0, "base", bE); d1.insert(0, "region", regions); d1.insert(0, "결정월", str(t))
                rec["reg_tree"].append(d1)
                past1 = df.loc[te, "past1"].values; bgp = X.loc[tr, "past1"].values[bg_idx]
                s2 = 0.5 * sE.copy(); j = F.index("past1"); s2[:, j] += 0.5 * H * (past1 - np.nanmean(bgp))
                b2 = 0.5 * bE + 0.5 * H * np.nanmean(bgp); p2 = 0.5 * pE + 0.5 * H * past1
                checks.append(dict(t=str(t), task="reg", model="E2", SHAP합_예측_최대차=float(np.max(np.abs(s2.sum(1) + b2 - p2)))))
                sE, bE, pE = s2, b2, p2
            d = pd.DataFrame(sE, columns=F); d.insert(0, "pred", pE); d.insert(0, "base", bE); d.insert(0, "region", regions); d.insert(0, "결정월", str(t))
            rec[task].append(d)
        if i % 6 == 0:
            print(f"  {a.tag} W={a.W} {t} ({i + 1}/{len(months)}) {time.time() - t0:.0f}s", flush=True)
    names = {"reg": "shap_E2_reg.csv", "reg_tree": "shap_E1_reg.csv", "up": "shap_E1_up.csv", "dn": "shap_E1_dn.csv"}
    D = {k: pd.concat(v, ignore_index=True) for k, v in rec.items() if v}
    for k, d in D.items():
        d.to_csv(os.path.join(out, names[k]), index=False, encoding="utf-8-sig")
    pm = pd.concat(per_model, axis=1)
    pm = pm.T.groupby(level=0).mean().T     # 같은 (과제|모형) 열을 달별로 평균
    for k, d in D.items():
        pm[{"reg": "reg|E2", "reg_tree": "reg|E1"}.get(k, f"{k}|E1")] = d[F].abs().mean()
    pm.index.name = "특성"; pm.to_csv(os.path.join(out, "shap_모형별_중요도.csv"), encoding="utf-8-sig")
    drv = driver_map(F, a.log)
    rows, grp, yr = [], [], []
    for k, d in D.items():
        imp = d[F].abs().mean(); sgn = d[F].mean(); share = 100 * imp / imp.sum()
        r = pd.DataFrame({"과제": k, "특성": F, "동인": [drv[f] for f in F], "평균절대SHAP": imp.values, "비중%": share.values,
                          "평균SHAP(부호)": sgn.values}).sort_values("평균절대SHAP", ascending=False)
        r["순위"] = np.arange(1, len(r) + 1); rows.append(r)
        g = r.groupby("동인")[["평균절대SHAP", "비중%"]].sum().sort_values("비중%", ascending=False).reset_index(); g.insert(0, "과제", k); grp.append(g)
        y = d.assign(연도=d["결정월"].str[:4]).groupby("연도")[F].apply(lambda x: x.abs().mean()).T
        y = (100 * y / y.sum()).round(2); y.insert(0, "과제", k); y.index.name = "특성"; yr.append(y.reset_index())
    pd.concat(rows).to_csv(os.path.join(out, "중요도_순위.csv"), index=False, encoding="utf-8-sig")
    pd.concat(grp).to_csv(os.path.join(out, "동인별_중요도.csv"), index=False, encoding="utf-8-sig")
    pd.concat(yr).to_csv(os.path.join(out, "연도별_중요도.csv"), index=False, encoding="utf-8-sig")
    C = pd.DataFrame(checks); C.to_csv(os.path.join(out, "점검.csv"), index=False, encoding="utf-8-sig")
    json.dump(dict(tag=a.tag, values=a.values, W=a.W, 평가=[str(months[0]), str(months[-1])], n_months=len(months), 배경표본=BG_N, thr=[RM.THR_UP, RM.THR_DN],
                   방법="interventional TreeSHAP (shap %s), 분류는 확률 단위, E1=트리 3종 평균, E2=0.5·E1+0.5·6·past1" % shap.__version__),
              open(os.path.join(out, "settings.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    m = C.dropna(subset=["model"]) if "model" in C else C
    print("점검: 저장 예측과 최대차", m.groupby("model")["저장예측과_최대차"].max().to_dict() if "저장예측과_최대차" in m else "-",
          "/ SHAP 합−예측 최대차", m.groupby("model")["SHAP합_예측_최대차"].max().to_dict())
    for r in rows:
        print(f"\n[{r['과제'].iloc[0]}] 상위 10:", ", ".join(f"{f.split('_')[0]}({s:.1f}%)" for f, s in zip(r["특성"].head(10), r["비중%"].head(10))))
    print("출력:", out)


if __name__ == "__main__":
    main()
