"""F_v6 4단계: 변수 묶음별로 '왜 도움이 됐나 / 안 됐나'를 자료 성질로 진단.
열마다 아래를 잰다 (입력 = S11 전체추가 입력표, Y = R-ONE 6개월 변화율 G6, 급락 = G6 ≤ −1)
  자료 시작      : 값이 처음 있는 결정월
  학습 결측률    : 평가 첫 달(2021-01) 4년 학습창(2016-07~2020-06 결정월)에서 값이 빈 비율 → 높으면 중앙값으로 채워져 정보가 사라짐
  지역 차이 몫   : 같은 달 시도 간 차이가 전체 변동에서 차지하는 몫 (0 = 17개 시도가 같은 값인 전국 공통 변수)
  Y 상관 (학습기·평가기) : 같은 행의 G6와 상관. 두 기간 부호가 바뀌면 국면에 따라 관계가 뒤집힘
  급락 구분력    : 급락 행과 아닌 행을 이 변수 하나로 가르는 ROC-AUC (0.5 = 구분 못 함, |AUC−0.5| 표시)
  기존 정보 중복 R² : 중간발표 47개 + past1·3·6 로 이 변수를 선형으로 설명하는 비율 (2016-07~2020-12). 높으면 이미 있는 정보
  모형 중요도 순위 : 2016-07~2020-06 결정월로 ET 급락 모형 한 번 학습 → 불순도 중요도 순위 (전체 열 중)
출력: out/04_변수진단.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
OUT = os.path.join(EXP, "analysis", "output")
d = pd.read_csv(os.path.join(OUT, "모형입력표_S11_전체추가.csv"), encoding="utf-8-sig")
base_cols = list(pd.read_csv(os.path.join(OUT, "모형입력표_S00_기준_중간발표.csv"), nrows=1, encoding="utf-8-sig").columns[11:])
V078 = [c for c in base_cols if c.startswith("V078")][0]
GROUP = {"RTMS": "실거래 X", "V09": "새 정책", "SENT": "심리 지역차", "REG": "규제지역", "JS": "역전세", "YT": "유튜브"}
new = [c for c in d.columns[11:] if c not in base_cols]
cols = [V078] + new + [c for c in base_cols if c.startswith(("V037", "V026", "V046"))]


def grp(c):
    if c == V078:
        return "중간발표 정책"
    for k, v in GROUP.items():
        if c.startswith(k):
            return v
    return "참고: 중간발표 상위 변수"


tr = d[(d.결정월 >= "2016-07") & (d.결정월 <= "2020-06")]
ev = d[(d.결정월 >= "2021-01") & (d.결정월 <= "2026-03") & d.G6.notna()]
pre = d[(d.결정월 >= "2016-07") & (d.결정월 <= "2020-12")]
Xb = pre[base_cols + ["past1", "past3", "past6"]]
Xb = SimpleImputer(strategy="median").fit_transform(Xb)
feat = ["past1", "past3", "past6"] + list(d.columns[11:])
trn = tr[tr.G6.notna()]
et = ExtraTreesClassifier(n_estimators=500, min_samples_leaf=5, max_features=0.5, random_state=0, n_jobs=-1)
et.fit(SimpleImputer(strategy="median").fit_transform(trn[feat]), (trn.G6 <= -1).astype(int))
rank = pd.Series(et.feature_importances_, index=feat).rank(ascending=False).astype(int)
rows = []
for c in cols:
    x = d[c]
    first = d.loc[x.notna(), "결정월"].min()
    miss = tr[c].isna().mean()
    q = d[["결정월", c]].dropna()
    tot = q[c].var()
    within = q.groupby("결정월")[c].var().mean() if tot > 0 else 0
    reg_share = min(within / tot, 1.0) if tot > 0 else 0       # 결측 때문에 1을 조금 넘는 경우는 1로

    def cor(df):
        z = df[[c, "G6"]].dropna()
        return z[c].corr(z["G6"]) if len(z) > 30 and z[c].std() > 0 else np.nan

    z = ev[[c, "G6"]].dropna()
    auc = roc_auc_score((z.G6 <= -1).astype(int), z[c]) if len(z) > 30 and z[c].std() > 0 and (z.G6 <= -1).any() else np.nan
    yv = pre[c]
    ok = yv.notna()
    r2 = LinearRegression().fit(Xb[ok.values], yv[ok]).score(Xb[ok.values], yv[ok]) if ok.sum() > 30 and yv[ok].std() > 0 else np.nan
    rows.append({"묶음": grp(c), "변수": c, "자료 시작(결정월)": first, "학습 결측률(16.07~20.06)": round(miss, 2),
                 "지역 차이 몫(0=전국공통)": round(reg_share, 2), "Y 상관 학습기(16.07~20.12)": round(cor(pre), 2),
                 "Y 상관 평가기(21.01~26.03)": round(cor(ev), 2), "급락 구분력 |AUC−0.5|": round(abs(auc - 0.5), 2) if pd.notna(auc) else np.nan,
                 "기존 정보 중복 R²": round(r2, 2) if pd.notna(r2) else np.nan, f"ET 급락 중요도 순위(/{len(feat)})": rank.get(c)})
T = pd.DataFrame(rows)
T.to_csv(os.path.join(EXP, "out", "04_변수진단.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 30)
print(T.to_string(index=False))
