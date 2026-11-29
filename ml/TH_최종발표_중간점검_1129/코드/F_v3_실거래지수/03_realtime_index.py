"""3단계: 실시간판 T1 (X 입력용, 미래 정보 없음).
월 m의 값 = m월까지 계약만으로 '최근 24개월 창' 회귀를 돌려 얻은 (m−1 → m) 변화만 이어 붙인 것.
  - 창이 24개월이 안 되는 초기(2011)는 있는 만큼(최소 6개월) 사용
  - 신고 지연(30일) 때문에 m월 값은 m+1월 말에 알 수 있음 → 모형에서 결정월 T에는 T−1월 값까지 사용
  - 2021.06 단절은 전체추정판과 같은 방식으로 보정
지역: 17개 시도 + 전국 + 강남지역·강북지역. 출력: work/realtime.pkl
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from rentlib import SIDO, WORK, fix_break, hedonic, kalman, ma3, to_index

WIN, MINWIN = 24, 6


def run_region(args):
    name, d = args
    months = sorted(d["ym"].unique())
    ch = {}
    for i in range(MINWIN - 1, len(months)):
        m, lo = months[i], months[max(0, i - WIN + 1)]
        t = hedonic(d[(d["ym"] >= lo) & (d["ym"] <= m)])
        if len(t) >= 2 and t.index[-1] == m and t.index[-2] == months[i - 1]:
            ch[m] = t.iloc[-1] - t.iloc[-2]
        else:
            ch[m] = np.nan
    s = pd.Series(ch).sort_index()
    logs = s.fillna(0).cumsum()
    logs.loc[months[MINWIN - 2]] = 0.0
    return name, logs.sort_index(), int(s.isna().sum())


def main():
    df = pd.read_pickle(os.path.join(WORK, "rent_clean.pkl"))
    df["sido"] = df["sido"].astype(str)
    df["cell"] = df["cell"].astype(str)
    cols = ["cell", "ym", "y", "fl1", "fl2", "fl20", "new0", "new1"]
    jobs = [("전국", df[cols])]
    seoul = df[df["sido"] == "서울"]
    jobs += [("강남지역", seoul.loc[seoul["gangnam"], cols]), ("강북지역", seoul.loc[~seoul["gangnam"], cols])]
    jobs += [(s, df.loc[df["sido"] == s, cols]) for s in SIDO]
    res = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for name, logs, nmiss in ex.map(run_region, jobs):
            res[name] = logs
            print(name, "완료, 빈 달", nmiss, flush=True)
    ix = {}
    for r, logs in res.items():
        fixed, j = fix_break(logs)
        ix[r] = to_index(fixed)
        print(r, "2021.06 바꾼 크기 %.2f%%p" % j)
    w = pd.DataFrame(ix).sort_index()
    rt = {"T1_실시간": w, "T1_실시간_MA3": ma3(w), "T1_실시간_KF": pd.DataFrame({r: kalman(w[r]) for r in w.columns})}
    pd.to_pickle(rt, os.path.join(WORK, "realtime.pkl"))


if __name__ == "__main__":
    main()
