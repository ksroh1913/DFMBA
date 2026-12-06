"""F_v7 14단계: 최종 모형(R19 = 중간발표 기준 32개 세트 + 심리 지역차, 실거래 X 없음)의 SHAP 설명.
평가와 똑같이 결정월마다 직전 4년(정답이 확정된 행)으로 XGB를 다시 학습 → 그 달 17개 시도 예측의 SHAP(xgboost 내장 TreeSHAP, pred_contribs).
  변화율: %p 단위 · 급등·급락: 로그오즈 단위. 평가 2021.01~2026.02 (F_v7 다른 결과와 같은 기간).
동인 묶음은 중간발표 PPT 14쪽(입력변수 표)의 6개 동인 + 월세 자체 흐름 + 심리 지역차 + 지역 표시.
출력: out/14_shap_long.csv, 14_shap_동인별.csv, 14_shap_변수순위.csv, 14_shap_급락추이.csv
"""
import importlib.util
import os
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
OUT = os.path.join(EXP, "out")
spec = importlib.util.spec_from_file_location("rm", os.path.join(EXP, "analysis", "rolling_models.py"))
rm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rm)
df, X, feats, expl = rm.load("2021-01", os.path.join(EXP, "analysis", "output", "모형입력표_R19_Y월세RONE_X기준+심리_32개.csv"))
fs = feats["full"]

D1 = ("V009", "V010", "V011", "V012", "V013", "V015", "V017", "V074")
D2 = ("V021", "V022", "V023", "V024", "V038", "V072", "V077")
D3 = ("V002", "V003", "V004", "V007", "V026", "V031", "V036")
D4 = ("V005", "V006", "V032", "V035")
D5 = ("V037", "V061")


def driver(f):
    if f.startswith("SENT_"):
        return "심리 지역차 (신규)"
    if f in ("past1", "past3", "past6"):
        return "월세 자체 흐름"
    if f.startswith("R_"):
        return "지역 표시"
    k = f[:4]
    for code, name in ((D1, "① 임차수요 압력"), (D2, "② 주택공급·재고"), (D3, "③ 매매·전세 시장"), (D4, "④ 임대시장 수급"), (D5, "⑤ 시장심리")):
        if k in code:
            return name
    return "⑥ 금리·대출·거시경제"


import sys
TABLES_ONLY = "--tables" in sys.argv
y_all = df["G6"]
months = [m for m in sorted(df["결정월"].unique()) if pd.Period("2021-01", "M") <= m <= pd.Period("2026-02", "M")]
rows = []
for task in (() if TABLES_ONLY else ("reg", "up", "dn")):
    mk = rm.models_for("reg" if task == "reg" else "clf", False)["XGB"][1]
    for t in months:
        te = (df["결정월"] == t).values
        trm = ((df["결정월"] >= t - 6 - 47) & (df["결정월"] <= t - 6)).values & y_all.notna().values
        tr = df.loc[df.index[trm]].sort_values(["결정월", "region"]).index   # 12-04 검증 반영: 평가와 같은 행 순서
        yt = y_all.loc[tr].values
        if task == "up":
            yt = (yt >= 1).astype(int)
        if task == "dn":
            yt = (yt <= -1).astype(int)
        if task != "reg" and (yt.sum() < 5 or (len(yt) - yt.sum()) < 5):
            continue
        m = mk().fit(X.loc[tr, fs].values, yt)
        imp, est = m.steps[0][1], m.steps[-1][1]
        Xi = imp.transform(X.loc[te, fs].values)
        cb = est.get_booster().predict(xgb.DMatrix(Xi), pred_contribs=True)
        pr = m.predict(X.loc[te, fs].values) if task == "reg" else m.predict_proba(X.loc[te, fs].values)[:, 1]
        for i, reg in enumerate(df.loc[te, "region"].values):
            for j, f in enumerate(fs):
                rows.append((task, str(t), reg, f, float(Xi[i, j]), float(cb[i, j]), float(pr[i]), float(y_all[te].values[i])))
    print(task, "완료", flush=True)
if TABLES_ONLY:
    sh = pd.read_csv(os.path.join(OUT, "14_shap_long.csv"), encoding="utf-8-sig")
else:
    sh = pd.DataFrame(rows, columns=["task", "t", "region", "feature", "x", "shap", "pred", "y"])
    sh["동인"] = sh["feature"].map(driver)
    sh.to_csv(os.path.join(OUT, "14_shap_long.csv"), index=False, encoding="utf-8-sig")

g = sh.groupby(["task", "feature"])
imp = g["shap"].apply(lambda v: np.abs(v).mean()).rename("평균|SHAP|").to_frame()
imp["방향"] = g.apply(lambda d: np.corrcoef(d["x"], d["shap"])[0, 1] if d["x"].std() > 0 else np.nan)
imp["몫%"] = imp["평균|SHAP|"] / imp.groupby("task")["평균|SHAP|"].transform("sum") * 100
imp["동인"] = [driver(f) for _, f in imp.index]
imp["순위"] = imp.groupby("task")["평균|SHAP|"].rank(ascending=False).astype(int)
imp = imp.sort_values(["task", "순위"])
imp.round(4).to_csv(os.path.join(OUT, "14_shap_변수순위.csv"), encoding="utf-8-sig")

ds = imp.reset_index().groupby(["task", "동인"])["몫%"].sum().unstack(0)   # 동인 몫 = 그 동인에 속한 변수 몫의 합
ds.round(2).to_csv(os.path.join(OUT, "14_shap_동인별.csv"), encoding="utf-8-sig")

dn = sh[sh.task == "dn"]
tt = dn.groupby(["t", "동인"])["shap"].mean().unstack().fillna(0)
tt["경보확률"] = dn.groupby("t")["pred"].mean()
tt["실제급락비율"] = dn.drop_duplicates(["t", "region"]).groupby("t")["y"].apply(lambda v: (v <= -1).mean())
tt.round(4).to_csv(os.path.join(OUT, "14_shap_급락추이.csv"), encoding="utf-8-sig")
print(ds.round(1).to_string())
for task in ("reg", "up", "dn"):
    q = imp.loc[task].head(8)
    print(task, [(f[:22], round(r["몫%"], 1), "+" if r["방향"] > 0 else "-") for f, r in q.iterrows()])
