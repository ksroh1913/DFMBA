# -*- coding: utf-8 -*-
"""
실험 정의. 실험 하나 = EXPERIMENTS 의 항목 하나. '기준' 은 main 의 ml/run_baseline.py 와 같은 설정이므로 고치지 않는다.

항목에 쓸 수 있는 키 (모두 선택, 안 쓰면 기준과 같다)
  설명  : 무엇을 바꿨는지 한 줄
  설정  : ml/run_baseline.py 의 변수 가공 설정을 바꾼다
          EXCLUDE(아예 뺄 열 접두어) · PRICE_HISTORY(M2 에서 뺄 가격 이력) · MAX_MISSING(결측 허용 비율)
          RATE_TOKENS(수준+12개월 차로 가공할 열 이름 조각) · FLOW_IDS(12개월 누적 로그로 가공할 변수)
  빼기  : 이름에 이 글자가 들어간 변수를 뺀다. 예: ["V064_", "V070_"]
  추가  : 함수(raw, d) -> {새 변수 이름: 값 Series}. M2 에 더한다
          raw = 2차 시트(region·month 순 정렬), d = 가공된 표. 두 표의 행 번호(index)가 같다.
          t월 행에는 t월 말까지 알 수 있던 값만 써야 한다(2차 시트는 이미 공표 시차 반영). 미래 값을 쓰면 안 된다.
  모형  : {이름: 모형을 새로 만드는 함수}. 주면 기준의 로짓·ET 대신 이 모형들만 돈다
  묶음  : 돌릴 변수 묶음. 기본 ("M1", "M2", "M3")

목표값·임계값·시험 구간·채점은 바꿀 수 없다. 바꾸면 기준과 비교할 수 없기 때문이다.
"""
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline


def _lag(raw, col_prefix, months):
    """예: 매매가격지수 3개월 변화율 같은 변수를 만드는 도우미 (지역별로 이전 값과 비교)."""
    col = [c for c in raw.columns if c.startswith(col_prefix)][0]
    x = raw[col].astype(float)
    return 100 * (x / x.groupby(raw["region"]).shift(months) - 1)


EXPERIMENTS = {
    "기준": {
        "설명": "main 의 ml/run_baseline.py 그대로 (M1·M2·M3 x 로짓·ET)",
    },
    "E01_실거래추가": {
        "설명": "전국 수집이 끝난 실거래 건수(V006·V007)를 M2 에 넣는다",
        "설정": {"EXCLUDE": ()},
    },
    "E02_전세가격추가": {
        "설명": "M2 에서 빼던 가격 이력 중 전세가격지수(V026)를 넣는다 (매매가격 V002 는 계속 뺀다)",
        "설정": {"PRICE_HISTORY": ("V002_",)},
    },
    "E03_매매3개월변화추가": {
        "설명": "매매가격지수 3개월 변화율을 M2 에 더한다 (추가 함수 예시)",
        "추가": lambda raw, d: {"추가_매매_3개월변화": _lag(raw, "V002_", 3)},
    },
    "E04_HGB": {
        "설명": "모형을 히스토그램 그래디언트 부스팅으로 바꾼다 (결측을 그대로 다룸, 비교는 기준의 같은 묶음 최고 모형)",
        "모형": {
            "HGB": lambda: make_pipeline(HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=40, l2_regularization=1.0,
                random_state=0)),
        },
    },
}
