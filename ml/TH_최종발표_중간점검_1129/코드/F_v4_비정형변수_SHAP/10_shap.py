"""F_v4 10단계: SHAP 설명 (방법론)
1) 무엇을 설명하나: 최종 후보 입력(실행C = 중간발표 변수 + 실거래 X변수 + 심리 지역차)으로 과제별 XGB를 평가와 똑같이
   결정월마다 직전 4년으로 다시 학습(2021.01~2026.03) → 그 달 17개 시도 예측의 SHAP(내장 TreeSHAP, pred_contribs)
   - 변화율: 단위 %p (예측 변화율을 몇 %p 올렸나/내렸나)  · 급등·급락: 로그오즈 (확률을 높였나/낮췄나)
   - XGB로 통일한 이유: 급락 최종 모형이 XGB이고, TreeSHAP을 추가 설치 없이 정확히 계산 가능. (변화율 ET·급등 RF는 순위만 비교하는 보조 설명)
2) 네 가지 그림
   A 전체 순위: 평균 |SHAP| 상위 12개 + 방향(변수값이 클수록 SHAP이 +인가 −인가)
   B 동인별 몫: 변수를 중간발표의 6개 동인 + '실거래 X변수'·'심리 지역차'·'자기 흐름'·'지역'으로 묶어 합계 몫
   C 시간에 따른 동인 기여(급락): 달마다 17개 시도 평균 SHAP을 동인별로 쌓아, 어느 시기에 무엇이 급락 경보를 끌어올렸나
   D 사례(급락): 실제 급락이 온 달 중 경보 확률이 가장 높았던 시도·월의 '왜' — 상위 8개 변수 기여
출력: out/10_shap_long.csv, out/10_shap_전체순위.csv, out/10_SHAP_*.png
"""
import importlib.util
import os
import warnings

import matplotlib
import numpy as np
import pandas as pd
import xgboost as xgb

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(EXP))
OUT = os.path.join(EXP, "out")
SRC = os.path.join(EXP, "실행C_심리지역차")
spec = importlib.util.spec_from_file_location("rm", os.path.join(SRC, "analysis", "rolling_models.py"))
rm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rm)
df, X, feats, expl = rm.load("2021-01")
fs = feats["full"]
cv = pd.read_csv(os.path.join(os.path.dirname(ROOT), "[중간발표] Model_Experiment", "[모델] 중간발표_최종_PPT작성", "1_최종_10차(43d0d3b)_노경수", "analysis", "output", "모형결과_10차", "contrib_var.csv"), encoding="utf-8-sig")
DRV = cv.drop_duplicates("feature").set_index("feature")["동인"].to_dict()


def driver(f):
    if f.startswith("T1_"):
        return "실거래 X변수"
    if f.startswith("SENT_"):
        return "심리 지역차"
    if f in ("past1", "past3", "past6"):
        return "R-ONE 자기 흐름"
    if f.startswith("R_"):
        return "지역 더미"
    return DRV.get(f, "기타")


def short(f):
    return f.replace("−", "-").split("_")[1][:16] if f.startswith("V") else f


y_all = df["G6"]
months = sorted(df.loc[df["결정월"] >= pd.Period("2021-01", "M"), "결정월"].unique())
rows = []
for task in ("reg", "up", "dn"):
    mk = rm.models_for("reg" if task == "reg" else "clf", False)["XGB"][1]
    for t in months:
        te = (df["결정월"] == t).values
        tr = ((df["결정월"] >= t - 6 - 47) & (df["결정월"] <= t - 6)).values & y_all.notna().values
        yt = y_all[tr].values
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
sh = pd.DataFrame(rows, columns=["task", "t", "region", "feature", "x", "shap", "pred", "y"])
sh["동인"] = sh["feature"].map(driver)
sh.to_csv(os.path.join(OUT, "10_shap_long.csv"), index=False, encoding="utf-8-sig")

# A 전체 순위 + 방향
g = sh.groupby(["task", "feature"])
imp = g["shap"].apply(lambda v: np.abs(v).mean()).rename("평균|SHAP|").to_frame()
imp["방향"] = g.apply(lambda d: np.corrcoef(d["x"], d["shap"])[0, 1] if d["x"].std() > 0 else np.nan)
imp["몫%"] = imp["평균|SHAP|"] / imp.groupby("task")["평균|SHAP|"].transform("sum") * 100
imp["동인"] = [driver(f) for _, f in imp.index]
imp["순위"] = imp.groupby("task")["평균|SHAP|"].rank(ascending=False).astype(int)
imp = imp.sort_values(["task", "순위"])
imp.round(4).to_csv(os.path.join(OUT, "10_shap_전체순위.csv"), encoding="utf-8-sig")

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11})
COL = {"실거래 X변수": "#D9692B", "심리 지역차": "#2A9D8F", "R-ONE 자기 흐름": "#1F2A44", "지역 더미": "#B8BCC6", "① 임차수요 압력": "#2F6DB5",
       "② 주택공급·재고 여건": "#8C6D31", "③ 금융여건·상대가격": "#6B4C9A", "④ 임대시장 수급·전환 구조": "#E9A23B", "⑤ 시장과열·단기 트리거": "#C85A8E",
       "⑥ 거시경기·금융시장 여건": "#5E8C61", "기타": "#999999"}
TT = {"reg": "변화율", "up": "급등", "dn": "급락"}
fig, ax = plt.subplots(1, 3, figsize=(17, 6))
for a, task in zip(ax, ("reg", "up", "dn")):
    d = imp.loc[task].head(12).iloc[::-1]
    a.barh([short(f) for f in d.index], d["몫%"], color=[COL.get(v, "#999") for v in d["동인"]])
    for k, (f, r) in enumerate(d.iterrows()):
        a.text(r["몫%"] + 0.2, k, "+" if r["방향"] > 0.2 else ("−" if r["방향"] < -0.2 else "±"), va="center", fontsize=11)
    a.set_title(f"{TT[task]}: 기여 상위 12 (몫 %)", loc="left")
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COL.values()]
fig.legend(handles, COL.keys(), loc="lower center", ncol=6, fontsize=9, frameon=False)
plt.tight_layout(rect=(0, 0.08, 1, 1))
plt.savefig(os.path.join(OUT, "10_SHAP_A_전체순위.png"), dpi=120)

# B 동인별 몫
dshare = sh.groupby(["task", "동인"])["shap"].apply(lambda v: np.abs(v).mean()).unstack(0)
dshare = dshare.div(dshare.sum()) * 100
dshare = dshare.loc[dshare.mean(axis=1).sort_values().index]
fig, a = plt.subplots(figsize=(9, 5.5))
yy = np.arange(len(dshare))
for k, task in enumerate(("reg", "up", "dn")):
    a.barh(yy + (k - 1) * 0.27, dshare[task], height=0.26, label=TT[task], color=["#9AA5B8", "#2F6DB5", "#D9692B"][k])
a.set_yticks(yy)
a.set_yticklabels(dshare.index)
a.set_xlabel("기여 몫 (%)")
a.legend(frameon=False)
a.set_title("동인별 기여 몫 (평균 |SHAP|, 2021.01~2026.03)", loc="left")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "10_SHAP_B_동인별.png"), dpi=120)
dshare.round(1).to_csv(os.path.join(OUT, "10_shap_동인별.csv"), encoding="utf-8-sig")

# C 시간에 따른 동인 기여 (급락)
dn = sh[sh.task == "dn"]
tt = dn.groupby(["t", "동인"])["shap"].mean().unstack().fillna(0)
tt.index = pd.PeriodIndex(tt.index, freq="M").to_timestamp()
fig, a = plt.subplots(figsize=(13, 5))
pos, neg = tt.clip(lower=0), tt.clip(upper=0)
bp, bn = np.zeros(len(tt)), np.zeros(len(tt))
for c in tt.columns:
    a.bar(tt.index, pos[c], bottom=bp, width=25, color=COL.get(c, "#999"), label=c)
    a.bar(tt.index, neg[c], bottom=bn, width=25, color=COL.get(c, "#999"))
    bp += pos[c].values
    bn += neg[c].values
p = dn.groupby("t")["pred"].mean()
p.index = pd.PeriodIndex(p.index, freq="M").to_timestamp()
a2 = a.twinx()
a2.plot(p.index, p.values, color="black", lw=1.6, label="급락 경보 확률(17개 시도 평균)")
a2.set_ylabel("경보 확률")
a.axhline(0, color="gray", lw=0.6)
a.set_ylabel("급락 쪽 기여 (로그오즈, + = 경보를 올림)")
a.set_title("급락 경보를 끌어올린 것은 무엇이었나 — 달마다 동인별 평균 SHAP", loc="left")
a.legend(loc="upper left", fontsize=8, ncol=4, frameon=False)
a2.legend(loc="upper right", fontsize=9, frameon=False)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "10_SHAP_C_급락추이.png"), dpi=120)

# D 사례: 실제 급락(y ≤ −1) 중 경보 확률 최고인 시도·월
case = dn[dn["y"] <= -1].drop_duplicates(["t", "region"]).sort_values("pred", ascending=False).iloc[0]
c = dn[(dn.t == case.t) & (dn.region == case.region)].copy()
c["abs"] = c["shap"].abs()
top = c.sort_values("abs", ascending=False).head(8).iloc[::-1]
fig, a = plt.subplots(figsize=(10, 5))
a.barh([f"{short(f)} = {x:.2f}" for f, x in zip(top.feature, top.x)], top["shap"], color=["#D9692B" if v > 0 else "#2F6DB5" for v in top["shap"]])
a.axvline(0, color="gray", lw=0.6)
a.set_xlabel("급락 쪽 기여 (로그오즈, + = 경보를 올림)")
a.set_title(f"사례: {case.region} {case.t} 급락 경보 확률 {case.pred:.0%} (실제 6개월 변화 {case.y:+.2f}%) — 왜 울렸나", loc="left")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "10_SHAP_D_사례.png"), dpi=120)
print("사례:", case.region, case.t, round(case.pred, 3), round(case.y, 2))
for task in ("reg", "up", "dn"):
    q = imp.loc[task].head(8)
    print(TT[task], [(short(f), round(r["몫%"], 1), "+" if r["방향"] > 0 else "-") for f, r in q.iterrows()])
print(dshare.round(1).to_string())
