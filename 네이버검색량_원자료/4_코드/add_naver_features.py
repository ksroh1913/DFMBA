# -*- coding: utf-8 -*-
"""
[절제 비교용] 10차 학습 데이터에 네이버 검색트렌드 변수 4개를 붙여 별도 CSV 로 저장

입력  analysis/output/모형입력표_10차_values.csv
      analysis/output/naver_trend_eda_series.csv        (전국 변환 계열, naver_trend_eda.py)
      analysis/output/naver_trend_eda_series_sido.csv   (시도 변환 계열)
출력  analysis/output/모형입력표_10차_values_naver.csv   (원본 열 + 새 열 4개, 맨 뒤에 추가 → rolling_models.py 의 설명변수에 자동 포함)

추가 변수 (탐색 결과 2026-10-25 로 선정)
  V080_네이버_시도상대_Δ12   : 시도 '<지역> 월세' 검색 Δ12log − 전국 '월세_일반' Δ12log  (지역 고유 관심 변화, 17개 시도 모두 양의 상관)
  V079_네이버_임차불안_Δ12log : 전세사기·역전세·깡통전세 검색 전년동월 로그차분 (하락 국면 신호, 부호 −, 소비심리와 독립)
  V079_네이버_월세비중_Δ12    : 월세/(월세+전세) 검색 비중의 전년동월 차 (소비심리 통제 후 +0.31)
  V079_네이버_월세일반_Δ12log : 월세 일반 검색 전년동월 로그차분 (비교용, 소비심리와 겹침)
  제외: 전환압력(2020.7~9 임대차3법 검색 폭증 한 사건이 지배), 전세금융(임차불안과 0.60 중복)

공표 시차 0: 데이터랩 월간값은 해당 월이 끝나면 바로 조회되므로 결정월 t 의 월말에 t 월 값을 앎.
값의 성격: 모두 로그차분·비율이라 상댓값(요청 안 최대=100)의 스케일 상수가 소거됨 → 조회 구간과 무관.
2016-01 이전·Δ12 를 만들 수 없는 2016 년은 결측 → 모형의 중앙값 대치가 처리(해당 창에서는 정보 없음).

사용법  python analysis/add_naver_features.py
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import ANALYSIS_OUTPUT_DIR  # noqa: E402

VALUES = os.path.join(ANALYSIS_OUTPUT_DIR, "모형입력표_10차_values.csv")
NAT = os.path.join(ANALYSIS_OUTPUT_DIR, "naver_trend_eda_series.csv")
SIDO = os.path.join(ANALYSIS_OUTPUT_DIR, "naver_trend_eda_series_sido.csv")
OUT = os.path.join(ANALYSIS_OUTPUT_DIR, "모형입력표_10차_values_naver.csv")

NEW = {
    "V080_네이버_시도상대_Δ12": ("sido", "시도검색__상대Δ12"),
    "V079_네이버_임차불안_Δ12log": ("nat", "전국__임차불안__Δ12log"),
    "V079_네이버_월세비중_Δ12": ("nat", "전국__월세비중__Δ12"),
    "V079_네이버_월세일반_Δ12log": ("nat", "전국__월세_일반__Δ12log"),
}


def main():
    v = pd.read_csv(VALUES, encoding="utf-8-sig")
    nat = pd.read_csv(NAT, encoding="utf-8-sig", index_col=0)
    nat.index.name = "연월"
    sido = pd.read_csv(SIDO, encoding="utf-8-sig")
    n0 = v.shape[1]
    for new, (src, col) in NEW.items():
        if src == "nat":
            m = nat[[col]].rename(columns={col: new}).reset_index().rename(columns={"연월": "결정월"})
            v = v.merge(m, on="결정월", how="left")
        else:
            m = sido[["region", "연월", col]].rename(columns={col: new, "연월": "결정월"})
            v = v.merge(m, on=["region", "결정월"], how="left")
    assert v.shape[1] == n0 + len(NEW)
    v.to_csv(OUT, index=False, encoding="utf-8-sig")
    an = v[v["구간"] == "분석"]
    print(f"-> {OUT}  {v.shape}  (원본 {n0}열 + {len(NEW)}열)")
    for c in NEW:
        s = an[c]
        print(f"   {c}: 분석구간 관측 {s.notna().sum()}/{len(s)}  첫 관측 {an.loc[s.notna(), '결정월'].min()}  평균 {s.mean():.3f}  표준편차 {s.std():.3f}")


if __name__ == "__main__":
    main()
