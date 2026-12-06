# experiment_TH2 — 최종발표 실험과 최종 모델 (2026-12-06)

국내 아파트 월세 6개월 흐름 예측과 급등락 조기경보. 팀 최종 코드(`final-model-v4` 브랜치)를 바탕으로 한 실험과 최종 모델입니다.

## ★ `4_final_model/` = 최종 모델 — 데이터만 모으면 바로 예측 + 동인 분석
새 달 자료를 모으기만 하면, 명령 두 줄로 17개 시·도의 **6개월 뒤 월세 변화율 · 급등/급락 경보 · 동인 분석**이 나옵니다.
```
# ① 자료 모으기: 팀 최종 코드(final-model-v4 브랜치)의 collect → preprocess → analysis/model_values.py
python 4_final_model/3_run/03_build_input.py --team <①을 돌린 폴더>   # 최신 입력표 (기존 값과 달라진 칸도 알려 줌)
python 4_final_model/3_run/04_forecast.py                             # 약 10초 → results/forecast_<결정월>/
```
- 나오는 것: `forecast.csv`·`forecast.json`(웹용) = 시·도별 6개월 변화율, 급등·급락 확률과 경보 / `drivers.csv` = 동인별 기여(시장심리·금리대출·매매전세·공급 등, 동인 단위 Shapley)
- 매번 같은 방법으로 다시 학습(최근 4년, 난수 고정)하므로 저장된 모델 파일이 필요 없음. 과거 달로 돌리면 평가 결과와 똑같이 나옴(`--month 2026-02` 확인)
- 예: 결정월 2026-11(2026.10 → 2027.04) 17개 시·도 평균 +1.43%, 급등 경보 12곳, 급락 0곳

| 폴더 | 무엇 | 돌리기 |
|---|---|---|
| `3_experiments/` | F_v6(서브 실험)·F_v7(교수님 의견 대응, R19) + 모든 실험을 같은 기간(1,054번)으로 다시 채점한 종합정리. 필요한 재료는 `data/`에 동봉 | `python run_all.py` (원자료·API 없이 보고서 HTML 3개까지) |
| `4_final_model/` | ★ 최종 모델 R19: 경제변수 32개 + 심리 지역차, Y = R-ONE 월세지수 / 변화율 앙상블3 · 급등 앙상블1 · 급락 XGB | `python 3_run/01_run_final.py` (평가) · `03_build_input.py` → `04_forecast.py` (지금 예측) |

- 평가: 결정월 2021.01~2026.02, 17개 시·도 × 62개월 = 1,054번
- 학습 결과(`4_final_model/results/`)는 올리지 않음 — 코드를 돌리면 다시 만들어짐
- 자세한 내용은 각 폴더 README
