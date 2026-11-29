"""15단계: 확산·국면 Y 계산법을 바꿔도 결과가 비슷한지 (견고성).
  F_오름1%   : 확산 Y에서 '오름' 기준을 0 → +1%로 (작은 움직임은 안 센다)
  F_3개월창  : 확산 Y 창을 6 → 3개월로 (모형 h=3)
  G_짧은주기 : 국면 Y 전환점 기준 k=6·국면 6·주기 15 → k=3·국면 3·주기 9개월 (전환점이 더 많아짐)
  G_반복임대 : 국면 Y를 T1 MA3 대신 반복임대 MA3 지수로
"""
import os

import pandas as pd

from rentlib import WORK

M = __import__("13_make_inputs_shape")
alt = pd.read_pickle(os.path.join(WORK, "alt_realtime.pkl"))
M.diffusion_inputs("실행F_견고_오름1pct", win=6, thr=1.0)
M.diffusion_inputs("실행F_견고_3개월창", win=3)
M.regime_inputs("실행G_견고_짧은주기", M.rt["T1_실시간_MA3"], M.rt["T1_실시간_MA3"], k=3, min_phase=3, min_cycle=9)
M.regime_inputs("실행G_견고_반복임대", alt["R_반복임대_MA3"], alt["R_반복임대_MA3"])
