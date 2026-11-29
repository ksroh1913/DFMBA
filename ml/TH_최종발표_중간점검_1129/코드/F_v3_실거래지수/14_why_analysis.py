"""14단계: 왜? 분석 (발표 페이지 재료)
[R] R-ONE은 왜 잘 맞나
  R1 매끈함: 월 변화 자기상관(시차 1~6), R-ONE vs T1 실시간판 (17개 시도 중앙값)
  R2 성능 분해: 0 예측 → AR(자기 흐름) → 최고 모형. 전체 개선 중 AR 몫
  R3 전이 회귀: R-ONE 월 변화 = Σ_{l=0..12} b_l · T1 월 변화(t−l)  (17개 시도 합동, 2015.07~)  → R², 평균 시차
  R4 실거래 잡음 몫: T1 월 변화 분산 중 13개월 중심 이동평균으로 설명되지 않는 비율
[X] 실거래 X는 왜 도움이 되나 (실행A)
  X1 선행: T1 6개월 변화(t)와 R-ONE 6개월 변화(t+k)의 상관, k = −6~12
  X2 선형 확인: R-ONE 자기 흐름만 vs + T1 past1·3·6 (확장창, 결정월 2021.01~)
  X3 어디서 좋아졌나: F_v1 vs A 오차를 R-ONE 전환점(±6개월) 근처/그 밖, 국면별로
  X4 SHAP: 실행A 설정 그대로 XGB를 3개월마다 다시 학습 → 내장 TreeSHAP(pred_contribs)로 변수 기여 순위
출력: out/14_*.csv, out/14_왜_분석.png
"""
import importlib.util
import os
import warnings

import matplotlib
import numpy as np
import pandas as pd
import xgboost as xgb

from rentlib import EXP, OUT, RAW, ROOT, SIDO, WORK

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
full = pd.read_pickle(os.path.join(WORK, "full.pkl"))
rt = pd.read_pickle(os.path.join(WORK, "realtime.pkl"))
r = pd.read_csv(os.path.join(RAW, "5_시장과열단기트리거", "V001_월세통합가격지수_A_2024_00054.csv"), encoding="utf-8-sig")
r = r[r["CLS_NM"].isin(SIDO) & (r["CLS_FULLNM"].isin(SIDO) | r["CLS_FULLNM"].str.startswith("전남광주>"))]
rone = r.pivot_table(index="WRTTIME_IDTFR_ID", columns="CLS_NM", values="DTA_VAL")
rone.index = rone.index.astype(int)
rone = rone.loc[:202607]
T1, T1r = full["T1"], rt["T1_실시간"]
out = {}


def dl(w):
    return np.log(w).diff() * 100


def ch(s, k):
    return (s / s.shift(k) - 1) * 100


# ---------- R1 ----------
r1 = []
for name, w in (("R-ONE", rone), ("T1 실시간", T1r), ("T1 실시간 MA3", rt["T1_실시간_MA3"])):
    d = dl(w).loc[201507:]
    r1.append({"지수": name, **{f"시차{k}": float(np.median([d[s].autocorr(k) for s in SIDO])) for k in range(1, 7)}})
r1 = pd.DataFrame(r1).set_index("지수").round(2)
r1.to_csv(os.path.join(OUT, "14_R1_자기상관.csv"), encoding="utf-8-sig")
print("[R1] 월 변화 자기상관\n", r1, "\n")

# ---------- R2 ----------
runs = [("R-ONE (F_v1)", os.path.join(ROOT, "History", "01_F_v1_10차기준재현_11-04"), 6), ("실거래 T1 (B)", os.path.join(EXP, "실행B_T1예측"), 6),
        ("실거래 T1 MA3 (B2)", os.path.join(EXP, "실행B2_T1예측_MA3"), 6), ("반복임대 MA3 (C2)", os.path.join(EXP, "실행C2_반복임대_MA3"), 6)]
r2 = []
for name, f, h in runs:
    m = pd.read_csv(os.path.join(f, "analysis", "output", "모형결과_10차", "metrics_summary.csv"), encoding="utf-8-sig")
    m = m[(m.h == h) & (m.W == 4)].set_index(["task", "model"])
    z, a = m.loc[("reg", "Zero"), "MAE"], m.loc[("reg", "AR(Ridge)"), "MAE"]
    b = m.loc[[("reg", x) for x in ("RF", "ET", "XGB")], "MAE"].min()
    row = {"Y": name, "0예측 MAE": z, "AR MAE": a, "최고 MAE": b, "맞힐 수 있는 몫%(1−최고/0예측)": (1 - b / z) * 100,
           "그중 AR 몫%": (z - a) / (z - b) * 100 if z > b else np.nan}
    for ev, ko in (("up", "급등"), ("dn", "급락")):
        c = m.loc[ev]
        base_, ar_, best_ = c.loc["Clim", "양성비율"], c.loc["AR(Logit)", "PR_AUC"], c.loc[["RF", "ET", "XGB", "Logit"], "PR_AUC"].max()
        row[f"{ko} PR 기준율→AR→최고"] = f"{base_:.2f}→{ar_:.2f}→{best_:.2f}"
        row[f"{ko} AR 몫%"] = (ar_ - base_) / (best_ - base_) * 100 if best_ > base_ else np.nan
    r2.append(row)
r2 = pd.DataFrame(r2).set_index("Y").round(2)
r2.to_csv(os.path.join(OUT, "14_R2_성능분해.csv"), encoding="utf-8-sig")
print("[R2] 성능 분해\n", r2.T, "\n")

# ---------- R3 ----------
L = 12
rows = []
for s in SIDO:
    y, x = dl(rone[s]), dl(T1[s])
    d = pd.DataFrame({"y": y, "yl1": y.shift(1), **{f"x{l}": x.shift(l) for l in range(L + 1)}}).loc[201507:].dropna()
    d["sido"] = s
    rows.append(d)
pan = pd.concat(rows)
for c in ["y", "yl1"] + [f"x{l}" for l in range(L + 1)]:
    pan[c + "_dm"] = pan[c] - pan.groupby("sido")[c].transform("mean")      # 시도 고정효과


def ols_r2(cols):
    A = pan[[c + "_dm" for c in cols]].to_numpy()
    yv = pan["y_dm"].to_numpy()
    b = np.linalg.lstsq(A, yv, rcond=None)[0]
    return b, 1 - ((yv - A @ b) ** 2).sum() / (yv ** 2).sum()


bx, r2x = ols_r2([f"x{l}" for l in range(L + 1)])
_, r2y = ols_r2(["yl1"])
_, r2xy = ols_r2(["yl1"] + [f"x{l}" for l in range(L + 1)])
w = pd.Series(bx, index=range(L + 1))
r3 = {"R²: T1 과거 13개월만": r2x, "R²: R-ONE 지난달만": r2y, "R²: 둘 다": r2xy, "T1 계수 합(장기 전이율)": w.sum(),
      "평균 시차(개월)": float((w.clip(lower=0) * w.index).sum() / w.clip(lower=0).sum())}
pd.Series(r3).round(3).to_csv(os.path.join(OUT, "14_R3_전이회귀.csv"), encoding="utf-8-sig")
w.round(4).to_csv(os.path.join(OUT, "14_R3_전이계수.csv"), encoding="utf-8-sig")
print("[R3] 전이 회귀", {k: round(v, 3) for k, v in r3.items()}, "\n계수", w.round(3).to_dict(), "\n")

# ---------- R4 ----------
r4 = {}
for name, wv in (("T1 전체판", T1), ("T1 실시간", T1r), ("R-ONE", rone)):
    sh = []
    for s in SIDO:
        d = dl(wv[s]).loc[201507:].dropna()
        sm = d.rolling(13, center=True).mean()
        e = (d - sm).dropna()
        sh.append(e.var() / d.loc[e.index].var() * 100)
    r4[name] = float(np.median(sh))
pd.Series(r4).round(1).to_csv(os.path.join(OUT, "14_R4_잡음몫.csv"), encoding="utf-8-sig")
print("[R4] 월 변화 분산 중 추세로 설명 안 되는 몫(%)", {k: round(v, 1) for k, v in r4.items()}, "\n")

# ---------- X1 ----------
x1 = {}
for k in range(-6, 13):
    x1[k] = float(np.median([ch(T1r[s], 6).loc[201507:].corr(ch(rone[s], 6).shift(-k).loc[201507:]) for s in SIDO]))
x1 = pd.Series(x1)
x1.round(3).to_csv(os.path.join(OUT, "14_X1_선행상관.csv"), encoding="utf-8-sig")
print("[X1] T1(t) vs R-ONE(t+k) 6개월 변화 상관:", x1.round(2).to_dict(), "\n")

# ---------- X2 ----------
A = pd.read_csv(os.path.join(EXP, "실행A_RONE예측_T1입력", "analysis", "output", "모형입력표_10차_values.csv"), encoding="utf-8-sig")
A["P"] = pd.PeriodIndex(A["결정월"], freq="M")
x2 = {}
for nm, cols in (("R-ONE 자기 흐름만", ["past1", "past3", "past6"]), ("+ T1 past1·3·6", ["past1", "past3", "past6", "T1_past1", "T1_past3", "T1_past6"])):
    d = A.dropna(subset=["G6"] + cols)
    e = []
    for t in sorted(d.loc[d["P"] >= pd.Period("2021-01", "M"), "P"].unique()):
        tr = d[(d["P"] <= t - 6) & (d["P"] > t - 6 - 48)]
        te = d[d["P"] == t]
        Xm = np.column_stack([np.ones(len(tr)), tr[cols]])
        b = np.linalg.lstsq(Xm, tr["G6"], rcond=None)[0]
        e.append(np.abs(te["G6"].values - np.column_stack([np.ones(len(te)), te[cols]]) @ b))
    x2[nm] = float(np.concatenate(e).mean())
print("[X2] 선형(4년 창) MAE:", {k: round(v, 3) for k, v in x2.items()}, "\n")
pd.Series(x2).round(3).to_csv(os.path.join(OUT, "14_X2_선형확인.csv"), encoding="utf-8-sig")

# ---------- X3 ----------
tp = pd.read_csv(os.path.join(EXP, "실행G0_국면Y_RONE", "전환점_목록.csv"), encoding="utf-8-sig")
tp["P"] = pd.PeriodIndex(tp["ym"].astype(str), freq="M")


def near_tp(region, t, win=6):
    q = tp[tp["지역"] == region]["P"]
    return bool(((q - t).map(lambda x: abs(x.n)) <= win).any()) if len(q) else False


def preds(folder, task, model):
    p = pd.read_csv(os.path.join(folder, "analysis", "output", "모형결과_10차", "predictions_h6.csv"), encoding="utf-8-sig")
    p = p[(p.W == 4) & (p.task == task) & (p.model == model)].copy()
    p["P"] = pd.PeriodIndex(p["t"], freq="M")
    return p.set_index(["P", "region"])


x3 = []
for task, model, metric in (("reg", "ET", "절대오차"), ("reg", "XGB", "절대오차"), ("dn", "XGB", "Brier"), ("up", "ET", "Brier")):
    a = preds(os.path.join(ROOT, "History", "01_F_v1_10차기준재현_11-04"), task, model)
    b = preds(os.path.join(EXP, "실행A_RONE예측_T1입력"), task, model)
    j = a[["y", "pred"]].join(b[["pred"]], rsuffix="_A").dropna()
    loss = (lambda y, p: np.abs(y - p)) if task == "reg" else (lambda y, p: (y - p) ** 2)
    j["L_v1"], j["L_A"] = loss(j["y"], j["pred"]), loss(j["y"], j["pred_A"])
    j["전환점근처"] = [near_tp(rg, t) for t, rg in j.index]
    for k, g in j.groupby("전환점근처"):
        x3.append({"과제": f"{task}-{model} {metric}", "구간": "R-ONE 전환점 ±6개월" if k else "그 밖", "행": len(g),
                   "F_v1": g["L_v1"].mean(), "A": g["L_A"].mean(), "개선%": (1 - g["L_A"].mean() / g["L_v1"].mean()) * 100})
x3 = pd.DataFrame(x3).round(3)
x3.to_csv(os.path.join(OUT, "14_X3_개선위치.csv"), index=False, encoding="utf-8-sig")
print("[X3] 어디서 좋아졌나\n", x3, "\n")

# ---------- X4 SHAP ----------
spec = importlib.util.spec_from_file_location("rmA", os.path.join(EXP, "실행A_RONE예측_T1입력", "analysis", "rolling_models.py"))
rm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rm)
df, X, feats, expl = rm.load("2021-01")
fs = feats["full"]
rows = []
months = sorted(df.loc[df["결정월"] >= pd.Period("2021-01", "M"), "결정월"].unique())[::3]
for task in ("reg", "dn"):
    mk = rm.models_for("reg" if task == "reg" else "clf", False)["XGB"][1]
    y_all = df["G6"]
    for t in months:
        te = (df["결정월"] == t).values
        tr = ((df["결정월"] >= t - 6 - 47) & (df["결정월"] <= t - 6)).values & y_all.notna().values
        yt = y_all[tr].values if task == "reg" else (y_all[tr] <= -1).astype(int).values
        if task == "dn" and yt.sum() < 5:
            continue
        m = mk().fit(X.loc[tr, fs].values, yt)
        imp, est = m.steps[0][1], m.steps[-1][1]
        cb = est.get_booster().predict(xgb.DMatrix(imp.transform(X.loc[te, fs].values)), pred_contribs=True)[:, :-1]
        for j, f in enumerate(fs):
            rows.append((task, str(t), f, float(np.abs(cb[:, j]).mean())))
sh = pd.DataFrame(rows, columns=["task", "t", "feature", "abs"])
x4 = sh.groupby(["task", "feature"])["abs"].mean().reset_index()
x4["share%"] = x4["abs"] / x4.groupby("task")["abs"].transform("sum") * 100
x4["rank"] = x4.groupby("task")["abs"].rank(ascending=False).astype(int)
x4 = x4.sort_values(["task", "rank"])
x4.round(4).to_csv(os.path.join(OUT, "14_X4_SHAP_실행A.csv"), index=False, encoding="utf-8-sig")
for task in ("reg", "dn"):
    q = x4[x4.task == task]
    t1 = q[q.feature.str.startswith("T1_")]
    print(f"[X4] {task}: T1 변수 순위 {t1['rank'].tolist()} / {len(q)}개, 합계 몫 {t1['share%'].sum():.1f}%  · 상위 8: {q.head(8)['feature'].tolist()}")

# ---------- 그림 ----------
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
r1.T.plot(ax=ax[0, 0], marker="o")
ax[0, 0].axhline(0, color="gray", lw=0.5)
ax[0, 0].set_title("① 월 변화 자기상관: R-ONE은 지난달 흐름이 그대로 이어짐")
ax[0, 0].set_xlabel("시차(개월)")
ax[0, 1].bar(w.index, w.values, color="#2a78d6")
ax[0, 1].set_title(f"② R-ONE 월 변화 = 실거래 과거 변화 가중합\n(R² {r2x:.2f}, 평균 {r3['평균 시차(개월)']:.1f}개월 늦게)")
ax[0, 1].set_xlabel("실거래 시차(개월)")
ax[1, 0].plot(x1.index, x1.values, "o-", color="#e34948")
ax[1, 0].axvline(0, color="gray", lw=0.5)
ax[1, 0].set_title(f"③ 실거래(t) vs R-ONE(t+k) 6개월 변화 상관: k={int(x1.idxmax())}에서 최고")
ax[1, 0].set_xlabel("k (+면 실거래가 먼저)")
q = x4[x4.task == "dn"].head(15).iloc[::-1]
ax[1, 1].barh(q["feature"].str.replace("−", "-").str.slice(0, 28), q["share%"], color=["#e34948" if f.startswith("T1_") else "#9a9a9a" for f in q["feature"]])
ax[1, 1].set_title("④ 실행A 급락 모형 SHAP 상위 15 (빨강 = 실거래)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "14_왜_분석.png"), dpi=110)
print("그림 저장")
