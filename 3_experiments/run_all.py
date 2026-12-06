"""F_v6 → F_v7 → 종합정리 HTML 을 순서대로 다시 돌린다. 필요한 자료는 data/ 에 모두 들어 있다.

  python run_all.py               전부 (모형 학습 포함, 몇 시간 · 중간에 멈춰도 다시 실행하면 이어서)
  python run_all.py --inputs      입력표 만들기만 (모형 학습·결과표 없이, 1분 안팎)
  python run_all.py F_v7 summary  그것만 (앞 단계 결과가 이미 있어야 함)
"""
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
INPUTS_ONLY = "--inputs" in sys.argv
V6, V7, SUM = "06_F_v6_sub_experiments_12-04", "07_F_v7_professor_feedback_12-04", "08_summary_report_12-06"
O6, O7 = os.path.join(V6, "analysis", "output"), os.path.join(V7, "analysis", "output")


def py(exp, script, inputs=False):
    """inputs=True 면 입력표를 만드는 단계 (--inputs 때도 실행)"""
    return ("py", exp, script, inputs)


def cp(exp, src, dst):
    return ("copy", exp, src, dst)


STEPS = [
    # F_v6: 팀 최종(final-model-v4) 코드로 서브 실험 S00~S17, Y01·Y02
    py(V6, "code/01_make_inputs.py", True), py(V6, "code/06_make_B32.py", True), py(V6, "code/07_make_driver_only.py", True),
    py(V6, "code/02_run_all.py"),                        # 모형 학습 (실험마다 rolling_models → ensemble_eval)
    py(V6, "code/03_tables.py"), py(V6, "code/04_diagnose.py"), py(V6, "code/05_report.py"),   # → out/F_v6_시도와_원인분석.html
    # F_v7: 교수님 의견 대응, 최종 모형 R19
    py(V7, "code/01_make_Y.py", True),
    # R00·R04 = F_v6 S00(중간발표 입력)·S04(+ 새 정책)를 그대로 복사한 것 (당시 손으로 복사, 만든 코드 없음)
    cp(V7, os.path.join(O6, "모형입력표_S00_기준_중간발표.csv"), os.path.join(O7, "모형입력표_R00_Y월세RONE_X기준.csv")),
    cp(V7, os.path.join(O6, "모형입력표_S04_정책둘다.csv"), os.path.join(O7, "모형입력표_R04_Y월세RONE_X기준+새정책.csv")),
    py(V7, "code/09_make_noRTMS.py", True), py(V7, "code/10_make_more.py", True),
    py(V7, "code/02_run_all.py"),                        # 모형 학습
    *[py(V7, f"code/{s}.py") for s in ("03_diagnose", "04_tables", "05_phase", "08_policy_boot", "11_lead", "12_run_horizon",
                                         "13_horizon_tables", "14_shap_final", "15_final_table", "16_shap_driver_group",
                                         "06_figs", "07_report")],   # 그림·보고서는 앞 표가 다 나온 뒤 (06은 11의 선행성 표를 읽음)
    # 종합정리: 모든 실험을 같은 기간(1,054번)으로 다시 채점 + 블록 부트스트랩 → out/F_v6-v7_시도와_원인분석_최종정리_12-06.html
    py(SUM, "01_rescore.py"), py(SUM, "02_report.py"),
]
KEY = {V6: "F_v6", V7: "F_v7", SUM: "summary"}

for e in (V6, V7):   # 결과가 들어갈 기본 폴더 (처음 받은 사본에는 없음)
    for sub in ("out", os.path.join("analysis", "output")):
        os.makedirs(os.path.join(ROOT, e, sub), exist_ok=True)

for kind, exp, a, b in STEPS:
    if ARGS and KEY[exp] not in ARGS:
        continue
    t0 = time.time()
    print(f"{KEY[exp]:8s} {os.path.basename(b) if kind == 'copy' else a:45s}", end=" ", flush=True)
    if kind == "copy":
        shutil.copy2(os.path.join(ROOT, a), os.path.join(ROOT, b))
        msg = "복사"
    elif INPUTS_ONLY and not b:
        msg = "건너뜀(--inputs)"
    else:
        subprocess.run([PY, "-X", "utf8", "-W", "ignore", os.path.join(ROOT, exp, *a.split("/"))], check=True)
        msg = "완료"
    print(f"{msg} ({time.time() - t0:.0f}초)", flush=True)
print("끝")
