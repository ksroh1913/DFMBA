"""F_v7 9단계: 실거래 X를 '보완용'으로 내리면 주 모형은? — 실거래 X를 뺀 R-ONE 모형 2개.
  R18 = 기준 + 새 정책 + 심리 지역차, 32개 세트 (S15에서 실거래 X 3열만 뺌)
  R19 = 기준 + 심리 지역차, 32개 세트
  R24 = R19 + 네이버 검색량 4열 (12/06 원자료를 받아 추가, 열은 F_v6 S09에서 가져옴)
"""
import os
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE); M = os.path.dirname(EXP)  # 3_experiments
F6 = os.path.join(M, "06_F_v6_sub_experiments_12-04", "analysis", "output"); OUT = os.path.join(EXP, "analysis", "output")
DROP = ["V009", "V015", "V017", "V024", "V007", "V056", "V057", "V059", "V069", "V071", "V035", "V044", "V047", "V049", "V066"]
s15 = pd.read_csv(os.path.join(F6, "모형입력표_S15_최종+심리32개.csv"), encoding="utf-8-sig")
s05 = pd.read_csv(os.path.join(F6, "모형입력표_S05_심리지역차.csv"), encoding="utf-8-sig")
r18 = s15.drop(columns=[c for c in s15.columns if c.startswith("RTMS_")])
r19 = s05.drop(columns=[c for c in s05.columns[11:] if c.split("_")[0] in DROP])
r18.to_csv(os.path.join(OUT, "모형입력표_R18_Y월세RONE_X기준+정책+심리_32개.csv"), index=False, encoding="utf-8-sig")
r19.to_csv(os.path.join(OUT, "모형입력표_R19_Y월세RONE_X기준+심리_32개.csv"), index=False, encoding="utf-8-sig")
s09 = pd.read_csv(os.path.join(F6, "모형입력표_S09_네이버검색량.csv"), encoding="utf-8-sig")
nav = [c for c in s09.columns if c.startswith("NAV_")]
r24 = r19.merge(s09[["region", "결정월"] + nav], on=["region", "결정월"], how="left")
r24.to_csv(os.path.join(OUT, "모형입력표_R24_Y월세RONE_X기준+심리+네이버_32개.csv"), index=False, encoding="utf-8-sig")
print("R18", r18.shape[1] - 11, "열 / R19", r19.shape[1] - 11, "열 / R24", r24.shape[1] - 11, "열")
