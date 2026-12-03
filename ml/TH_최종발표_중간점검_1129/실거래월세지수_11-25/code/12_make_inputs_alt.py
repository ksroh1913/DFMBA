"""12단계: 다른 지수화 방법(10단계)을 Y로 한 입력표. 규칙은 실행B·B2와 같음(6개월, 기준 C, X = 10차 변수 + R-ONE past).
  실행C_반복임대 / 실행C2_반복임대_MA3 / 실행D2_층화중위_MA3 / 실행E2_이중대체_MA3
  (층화중위·이중대체 원지수는 월 변화 잡음이 T1의 3배라 평활판만 시험)
"""
import os

import pandas as pd

from inputs_lib import write
from rentlib import WORK

alt = pd.read_pickle(os.path.join(WORK, "alt_realtime.pkl"))
write("실행C_반복임대", alt["R_반복임대"], [6])
write("실행C2_반복임대_MA3", alt["R_반복임대_MA3"], [6])
write("실행D2_층화중위_MA3", alt["S_층화중위_MA3"], [6])
write("실행E2_이중대체_MA3", alt["D_이중대체_MA3"], [6])
