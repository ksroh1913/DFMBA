"""F_v6 7단계: 팀원(박준우, experiment_JP 11/28) '모멘텀 + 동인 하나' 결과를 우리 틀에서 확인.
박준우 결과: M1(월세 모멘텀) + ④ 임대시장 수급·전환만 넣으면 ET RMSE 0.91배(5년 중 4년 개선, 연 1회 재학습·2021~25 평가).
만드는 것: S16_모멘텀만 (경제변수 없음, 상수 1열 — 트리는 무시), S17_모멘텀+④ (V005·V006·V032·V035 4열)
past1·3·6과 지역 더미는 rolling_models가 늘 넣으므로 '모멘텀만' = 경제변수 0개.
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "analysis", "output")
d = pd.read_csv(os.path.join(OUT, "모형입력표_S00_기준_중간발표.csv"), encoding="utf-8-sig")
key, ex = list(d.columns[:11]), list(d.columns[11:])
four = [c for c in ex if c.split("_")[0] in ("V005", "V006", "V032", "V035")]
assert len(four) == 4, four
m = d[key].copy()
m["CONST"] = 1.0
m.to_csv(os.path.join(OUT, "모형입력표_S16_모멘텀만.csv"), index=False, encoding="utf-8-sig")
d[key + four].to_csv(os.path.join(OUT, "모형입력표_S17_모멘텀+임대수급.csv"), index=False, encoding="utf-8-sig")
print("S16: 0열(+상수), S17:", four)
