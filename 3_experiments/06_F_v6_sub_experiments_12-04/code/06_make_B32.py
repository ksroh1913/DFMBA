"""F_v6 6단계: '변수 조정' 세트 B 재현 — 경제변수 47개에서 15개 삭제(중복 묶음 정리) → 32개.
삭제 목록은 변수 조정 보고서(변수 조정 성과 비교 html, 12/04 사용자 전달)와 final-model-v4 *_B32 입력표 기준.
만드는 것: S13_기준32개(기준 32), S14_최종32개(최종 모형 ① 32), S15_최종+심리32개(최종 모형 + 심리 지역차 32)
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "analysis", "output")
DROP = ["V009", "V015", "V017", "V024", "V007", "V056", "V057", "V059", "V069", "V071", "V035", "V044", "V047", "V049", "V066"]
for src, tag in (("S00_기준_중간발표", "S13_기준32개"), ("S10_최종_실거래X+정책둘다", "S14_최종32개"), ("S12_실거래X+정책둘다+심리지역차", "S15_최종+심리32개")):
    d = pd.read_csv(os.path.join(OUT, f"모형입력표_{src}.csv"), encoding="utf-8-sig")
    cols = [c for c in d.columns[11:] if c.split("_")[0] in DROP]
    assert len(cols) == 15, (src, cols)
    d.drop(columns=cols).to_csv(os.path.join(OUT, f"모형입력표_{tag}.csv"), index=False, encoding="utf-8-sig")
    print(tag, len(d.columns) - 11, "→", len(d.columns) - 11 - 15)
