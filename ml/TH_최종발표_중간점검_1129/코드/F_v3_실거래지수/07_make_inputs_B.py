"""7단계: 실행B 변형 — Y 잡음 줄이기. 시점 규칙·기준 C·행 범위는 06(실행B)과 같다 (공통 함수는 inputs_lib.py).
  B2: Y = T1 실시간판 3개월 이동평균(MA3)의 6개월 변화   (MA3도 s−1월까지 자료만 → 미래 정보 없음)
  B3: Y = T1 실시간판의 12개월 변화
  B4: Y = T1 실시간판 MA3의 12개월 변화
모멘텀(past1·3·6·12)은 Y와 같은 지수로, X = 10차 설명변수 + R-ONE past1·3·6.
"""
import os

import pandas as pd

from inputs_lib import write
from rentlib import WORK

rt = pd.read_pickle(os.path.join(WORK, "realtime.pkl"))
write("실행B2_T1예측_MA3", rt["T1_실시간_MA3"], [6])
write("실행B3_T1예측_12개월", rt["T1_실시간"], [12])
write("실행B4_T1예측_MA3_12개월", rt["T1_실시간_MA3"], [12])
