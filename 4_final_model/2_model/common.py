"""최종 모델 공통 설정: 결과 저장 위치."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 4_final_model
ANALYSIS_OUTPUT_DIR = os.path.join(ROOT, "results")
