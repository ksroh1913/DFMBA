"""F_v6 1단계: 팀원 최종(final-model-v4) 코드·자료를 기준으로 서브 실험 입력표를 만든다.
기준 = 중간발표 입력(경제변수 47개, 중간발표 정책 V078 LTV·DSTI 규제변경 12개월 합 포함) = 팀원 `모형입력표_10차_values.csv`
더하는 열은 맨 뒤에 붙인다(팀원 rolling_models 는 12번째 열부터 전부 설명변수로 씀).
  실거래 X  : RTMS_past1·3·6 (팀원 final1 입력표, = 우리 T1 실시간판 1·3·6개월 변화)
  새 정책    : V090~V092 대출·세제·임대차 기조 12개월 합 (팀원 final1 입력표)
  심리 지역차 : SENT_소비심리_지역차·SENT_매매수급_지역차 (우리 F_v4 실행C)
  규제지역   : REG_* 5열 (우리 F_v4 실행A)  · 역전세: JS_역전세비율 (F_v4 실행D)
  유튜브     : YT_* 5열 (F_v4 실행F)
  네이버 검색량: NAV_* 4열 (팀원이 12/06 올린 데이터랩 원자료로 여기서 계산, 아래 naver())
모든 열은 결정월 s에 s−1월까지 자료만 쓰도록 원래 실험에서 이미 맞춰 둔 값.
Y=실거래 실험은 팀원 입력표(final3base·final3)를 그대로 복사.
"""
import os
import shutil

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
M = os.path.dirname(EXP)  # 3_experiments
TM = os.path.join(M, "data", "team_final-model-v4_output")
NEWF = os.path.join(M, "data", "from_F_v3_v4", "new_features_F_v4.csv")   # F_v4 실행C·A·D·F 입력표에서 뽑은 새 변수 열 (+ 확인용 V078)
OUT = os.path.join(EXP, "analysis", "output")
NAV = os.path.join(M, "data", "naver_search")
K = ["region", "결정월"]
V078 = "V078_LTV·DSTI규제변경더미(사용자제공_Demand_index_최근12개월 변경 합"


def rd(p):
    return pd.read_csv(p, encoding="utf-8-sig")


def ours(run):
    return rd(os.path.join(run, "analysis", "output", "모형입력표_10차_values.csv"))


base = rd(os.path.join(TM, "모형입력표_10차_values.csv"))
f1 = rd(os.path.join(TM, "모형입력표_10차_final1_TH.csv"))
c = reg = js = yt = rd(NEWF)



def naver(lag=1):
    """네이버 데이터랩 검색어트렌드 → 시도 × 결정월 4열 (팀원 11/07 시험과 같은 4개 변수).
    ratio는 조회마다 최댓값 = 100인 상댓값이라 전년동월 로그차분·비중 차처럼 스케일이 사라지는 꼴만 쓴다.
      NAV_시도상대_Δ12    : 시도 '<지역> 월세' 검색 Δ12log − 전국 '월세 일반' Δ12log
      NAV_임차불안_Δ12log : 전세사기·역전세·깡통전세 등 검색 Δ12log (전국)
      NAV_월세비중_Δ12    : 월세 / (월세 + 전세) 검색 비중의 전년동월 차 (전국)
      NAV_월세일반_Δ12log : 월세 일반 검색 Δ12log (전국)
    시차: 결정월 s에 s−lag월 값. 기본 1 = 다른 열과 같은 규칙(s−1월까지). 팀원 11/07 시험은 0(그달 값).
    팀원 변환값(3_변환계열)과 같은지 2026-12-06 확인 (최대 차이 1e-16)."""
    nat = rd(os.path.join(NAV, "V079_네이버검색트렌드_전국.csv")).pivot_table(index="연월", columns="그룹", values="ratio")
    sido = rd(os.path.join(NAV, "V080_네이버검색트렌드_시도.csv")).pivot_table(index="연월", columns="광역지자체", values="ratio")
    ln = np.log(nat)
    gen = ln["월세_일반"].diff(12)
    f = pd.DataFrame({"NAV_임차불안_Δ12log": ln["임차불안"].diff(12),
                      "NAV_월세비중_Δ12": (nat["월세"] / (nat["월세"] + nat["전세"])).diff(12),
                      "NAV_월세일반_Δ12log": gen})
    rel = np.log(sido).diff(12).sub(gen, axis=0).stack().rename("NAV_시도상대_Δ12").reset_index()
    rel.columns = ["연월", "region", "NAV_시도상대_Δ12"]
    d = rel.merge(f.reset_index(), on="연월")
    d["결정월"] = (pd.PeriodIndex(d["연월"], freq="M") + lag).astype(str)
    return d[K + ["NAV_시도상대_Δ12", "NAV_임차불안_Δ12log", "NAV_월세비중_Δ12", "NAV_월세일반_Δ12log"]]


nav = naver()
# 우리 입력표의 경제변수가 팀원 기준과 같은지 확인
chk = base[K + [V078]].merge(c[K + [V078]], on=K, suffixes=("", "_우리"))
print("V078 일치:", (chk[V078].fillna(-9) == chk[V078 + "_우리"].fillna(-9)).mean())

G = {"실거래X": (f1, ["RTMS_past1", "RTMS_past3", "RTMS_past6"]),
     "새정책": (f1, ["V090_정책_대출기조_Δ12", "V091_정책_세제기조_Δ12", "V092_정책_임대차기조_Δ12"]),
     "심리지역차": (c, ["SENT_소비심리_지역차", "SENT_매매수급_지역차"]),
     "규제지역": (reg, ["REG_규제비중", "REG_투기과열비중", "REG_국면", "REG_규제비중_Δ6", "REG_실효LTV"]),
     "역전세": (js, ["JS_역전세비율"]),
     "유튜브": (yt, ["YT_언급비중", "YT_관심급증", "YT_감성", "YT_감성_전국", "YT_감성_지역차"]),
     "네이버": (nav, ["NAV_시도상대_Δ12", "NAV_임차불안_Δ12log", "NAV_월세비중_Δ12", "NAV_월세일반_Δ12log"])}


def make(tag, add=(), drop_v078=False):
    d = base.copy()
    if drop_v078:
        d = d.drop(columns=[V078])
    for g in add:
        src, cols = G[g]
        d = d.merge(src[K + cols], on=K, how="left")
    d.to_csv(os.path.join(OUT, f"모형입력표_{tag}.csv"), index=False, encoding="utf-8-sig")
    print(tag, d.shape[1] - 11, "개 설명변수 열")


EXPS = [("S00_기준_중간발표", (), False),
        ("S01_실거래X", ("실거래X",), False),
        ("S02_정책없음", (), True),
        ("S03_정책교체_새정책만", ("새정책",), True),
        ("S04_정책둘다", ("새정책",), False),
        ("S05_심리지역차", ("심리지역차",), False),
        ("S06_규제지역", ("규제지역",), False),
        ("S07_역전세", ("역전세",), False),
        ("S08_유튜브", ("유튜브",), False),
        ("S09_네이버검색량", ("네이버",), False),
        ("S10_최종_실거래X+정책둘다", ("실거래X", "새정책"), False),
        ("S11_전체추가", ("실거래X", "새정책", "심리지역차", "규제지역", "역전세", "유튜브"), False),
        ("S12_실거래X+정책둘다+심리지역차", ("실거래X", "새정책", "심리지역차"), False)]
for tag, add, dr in EXPS:
    make(tag, add, dr)
for src, tag in (("모형입력표_10차_final3base_TH.csv", "Y01_Y실거래_X중간발표"), ("모형입력표_10차_final3_TH.csv", "Y02_Y실거래_X중간발표+새정책")):
    shutil.copy(os.path.join(TM, src), os.path.join(OUT, f"모형입력표_{tag}.csv"))
    print(tag, "복사")
