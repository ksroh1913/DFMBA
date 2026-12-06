# 최종 모델 R19 — 국내 아파트 월세 6개월 흐름 예측과 급등락 조기경보

## 한눈에
- **Y:** R-ONE(한국부동산원) 아파트 월세지수의 6개월 뒤 변화율(%), 17개 시·도
- **X:** 경제변수 32개(팀 47개에서 중복 8 + 자료 품질 7 삭제) + 심리 지역차(지역 심리 − 전국 심리) + 월세 자체 흐름 + 지역 더미
- **학습:** 최근 4년 롤링 윈도우(48개월 × 17 = 816행), 매달 다시 학습
- **과제별 모델:** 변화율 = 앙상블3(RF·ET·XGB·추세·AR을 최근 1년 오차 역수로 가중), 급등 = 앙상블1(RF·ET·XGB 평균), 급락 = XGB
- **사건:** 6개월 뒤 변화율 ≥ +1% 급등, ≤ −1% 급락. 경보 = 확률이 학습 기간 사건 비율 이상

### ⚠ 두 가지 기간을 헷갈리지 않게
| | 성능 평가 (기존 모델) | 이번 예측 (최종 예측) |
|---|---|---|
| 입력표 | `1_input/model_input_final.csv` | `1_input/model_input_latest.csv` (12-06 최신 자료) |
| R-ONE 자료 | 2026-08까지 | **2026-10까지** |
| 결정월 | 2021-01 ~ **2026-02** (6개월 뒤 정답이 확인된 마지막 달) | **2026-11** 하나 |
| 맞히는 기간 | 각 결정월의 직전 달 → 6개월 뒤 (마지막: 2026-01 → 2026-07) | **2026-10 → 2027-04** |
| 결과 | `results/ensemble_R19_from202101_to202602/` (발표·보고서의 모든 성능 숫자) | `results/forecast_2026-11/` (발표 '최종 모델 예측 결과' 쪽) |

- 모델은 한 번 학습해 저장하는 게 아니라 **결정월마다 최근 4년으로 다시 학습**합니다. 그래서 '2월까지 학습한 모델'과 '10월까지 학습한 모델'이 따로 있는 게 아니라, 자료가 늘어난 만큼 학습 구간도 함께 뒤로 밀립니다.
- 같은 원자료로 만들면 두 입력표의 겹치는 행은 똑같습니다(달라진 값은 정부 통계 수정분, `build_check.csv`).

## 성능 (평가 2021.01~2026.02, 1,054번)
| | 변화율 오차 | 급등 PR-AUC | 급등 F1 | 급락 PR-AUC | 급락 F1 | 급락 BSS |
|---|---|---|---|---|---|---|
| 단순 모형(AR) | 0.769 | 0.750 | 0.756 | 0.562 | 0.429 | 0.337 |
| 중간발표 | 0.651 | 0.819 | 0.749 | 0.681 | 0.573 | 0.384 |
| **최종 R19** | **0.661** | **0.840** | 0.746 | **0.754** | **0.660** | **0.465** |

## 폴더
```
4_final_model\
 ├─ README.md · requirements.txt (파이썬 패키지, python 3.13)
 ├─ 1_input\  model_input_final.csv (평가에 쓴 입력표: 17개 시·도 × 결정월 2014.01~2026.09, 2,601행 × 45열) · 입력표_만든과정.md
 │            model_input_latest.csv (최신 자료 입력표, 03_build_input.py 가 만듦: 12-06 기준 결정월 ~2026.11, 2,635행) · build_check.csv (기존 행과 달라진 값)
 ├─ 2_model\  rolling_models.py (RF·ET·XGB·AR 롤링 학습·예측) · ensemble_eval.py (앙상블1·2·3 + 채점) · common.py (결과 위치)
 ├─ 3_run\    01_run_final.py (★ 평가: 한 번에 돌리기 + 기록과 비교) · 02_shap_driver_groups.py (동인 단위 Shapley) · reference_summary.csv (발표·보고서 숫자 기록)
 │            03_build_input.py (최신 자료 → model_input_latest.csv) · 04_forecast.py (★ 지금 예측: 가장 최근 결정월 → 6개월 뒤, 웹용 JSON)
 └─ results\  돌리면 생김 (깃허브에는 올리지 않음)
     ├─ model_results_R19\                    RF·ET·XGB·AR 예측 (predictions_h6.csv 등)
     ├─ ensemble_R19_from202101_to202602\     summary_h6_W4.csv(요약) · ensemble_predictions · by_year · by_region · bootstrap · E3_weights
     ├─ shap\                                  driver_shapley_long · driver_share · driver_by_regime · crash_monthly_decomp · shap_check
     └─ forecast_<결정월>\                     forecast.csv · forecast.json(웹용) · drivers.csv(동인 분해) · e3_weights.csv · fill_log.csv · model_detail.csv
```
이 폴더만 있으면 돌아갑니다 (다른 폴더를 읽지 않음). 표 안의 열 이름(`결정월`, `E3_적응가중` 등)은 한글 그대로입니다.

## 돌리기
```
pip install -r requirements.txt
python 3_run/01_run_final.py          # 학습(수 분~십수 분) → 앙상블·채점 → 기록과 비교
python 3_run/02_shap_driver_groups.py # 오래 걸림 (조합 256개 × 매달 재학습) → results/shap
```

## 매달 지금 예측 (웹 서비스용)
```
# ① 팀 최종 코드(2_team_final-model-v4)로 새 자료 받기·전처리: collect_* → preprocess/prep_rone_sentiment·prep_rone_supply_demand → analysis/model_values.py
python 3_run/03_build_input.py --team <①을 돌린 폴더>   # → 1_input/model_input_latest.csv (+ 기존 행과 달라진 값 build_check.csv)
python 3_run/04_forecast.py                             # → results/forecast_<결정월>/ (약 10초)
```
- 결정월 T = R-ONE 월세지수가 T−1월까지 나온 가장 늦은 달. 예측 = T−1월 → T+5월 변화율, 급등(≥+1%)·급락(≤−1%) 확률과 경보
- 학습 = 정답이 확인된 결정월 s ≤ T−6 중 최근 4년(816행). 저장된 모델 파일 없이 매번 같은 방법으로 다시 학습(난수 고정)
- 최근 달에 공표가 늦은 변수의 빈칸은 그 시·도의 가장 최근 값으로 채움(최대 6개월, `fill_log.csv`). `--no-fill` 이면 모델 규칙(학습창 중앙값)
- 확인: `python 3_run/04_forecast.py --month 2026-02 --values 1_input/model_input_final.csv --no-fill` → 평가 결과(results/ensemble_R19…)와 같음
  (12-06 확인: 변화율 앙상블3 차이 3e-8, 급등·급락 확률 차이 1e-11 이하)

### 12-06 최신 예측 (결정월 2026-11: 2026-10 → 2027-04)
- 17개 시·도 평균 +1.43%, 급등 경보 12곳(서울·경기·인천·세종 등), 급락 경보 0곳. 서울 +3.84%, 경기 +3.36%, 제주 −0.68%
- 동인 분해(앙상블1 평균 +1.26% = 기준값 +0.40 + 기여): 시장심리 +0.33 · 매매·전세 가격 +0.30 · 월세 자체 흐름 +0.30 · 금리·대출·거시 −0.18 · 임대수급 +0.06 · 임차수요 +0.05 · 공급 +0.01 (%p)
- 빈칸 채움 44칸(KOSPI·LTV 더미 전 지역, 광주·전남 공급 변수: 2026-07 행정구역 통합 뒤 자료 없음). 채우지 않아도 변화율 차이 최대 0.04%p

## 남은 일
- (12-06 끝) 지금 예측 스크립트 `04_forecast.py`, 입력표 만들기 `03_build_input.py`
- 팀 수집·전처리(①)까지 한 번에 묶기, 웹(khmi.kr)에 JSON 넘기기 (KHMI 저장소·배포는 팀이 정할 때)
