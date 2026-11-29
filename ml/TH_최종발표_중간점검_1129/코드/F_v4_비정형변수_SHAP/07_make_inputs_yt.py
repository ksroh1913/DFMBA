"""F_v4 7단계: 유튜브 변수 입력표. 기준 = F_v3 실행A. 실행F_유튜브 = 기준 + YT 변수 5개.
2018년 이전은 영상이 거의 없어 비어 있음(모형이 중앙값으로 채움). 지방 시도 감성은 영상이 적어 대부분 비어 있음.
"""
import os
import shutil

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(EXP))
F3 = os.path.join(ROOT, "History", "03_F_v3_실거래월세지수_11-25")
base = pd.read_csv(os.path.join(F3, "실행A_RONE예측_T1입력", "analysis", "output", "모형입력표_10차_values.csv"), encoding="utf-8-sig")
P = pd.PeriodIndex(base["결정월"], freq="M")
yt = pd.read_pickle(os.path.join(EXP, "work", "features_yt.pkl"))
b = base.copy()
for k, w in yt.items():
    b[k] = [w.at[p, r] if p in w.index else float("nan") for p, r in zip(P, base["region"])]
d = os.path.join(EXP, "실행F_유튜브", "analysis", "output")
os.makedirs(d, exist_ok=True)
b.to_csv(os.path.join(d, "모형입력표_10차_values.csv"), index=False, encoding="utf-8-sig")
shutil.copy2(os.path.join(F3, "code", "rolling_models_v3.py"), os.path.join(EXP, "실행F_유튜브", "analysis", "rolling_models.py"))
print(b.shape, {k: round(b.loc[P >= pd.Period("2021-01", "M"), k].isna().mean() * 100, 1) for k in yt})
