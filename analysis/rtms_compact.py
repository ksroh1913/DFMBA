# -*- coding: utf-8 -*-
"""
[전처리 1단계] 아파트 전월세 실거래 건별 raw(시군구별 CSV, 수 GB) -> 시도별 압축본 (헤도닉 지수 입력)

입력  raw/4_임대시장수급전환구조/V006_아파트전월세실거래/<시도>/V006_<시군구코드>_<시군구>.csv
출력  raw/_compact_rtms/<시도>.csv   (필요한 열만, 갱신계약·취소추정분 제외, 숫자 변환 완료)
      raw/_compact_rtms/_state.json  (처리한 파일 목록 — 중단 뒤 이어서 실행)

작업 VM 의 호출당 실행 시간 한도(약 3분) 때문에 --max-seconds 안에서 처리할 수 있는 파일만 처리하고 상태를 남긴다.
모든 파일이 끝날 때까지 같은 명령을 반복 실행하면 된다 (끝나면 'done' 출력).

행 단위 정제 (analysis/prep_rtms_rent_index.py 와 동일)
  - _dealYmd 별 _lastSeen 최신 확인분만 (응답에서 사라진 건 = 취소 추정)
  - contractType '갱신' 제외 (직전 계약 조건에 묶여 시세 아님)
  - 전용면적 > 0, 보증금·계약연도 결측 제외

사용법  python analysis/rtms_compact.py [--sido 서울 ...] [--max-seconds 150]
"""

import argparse
import glob
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import RAW_DIR  # noqa: E402

SRC = os.path.join(RAW_DIR, "4_임대시장수급전환구조", "V006_아파트전월세실거래")
DST = os.path.join(RAW_DIR, "_compact_rtms")        # 갱신 제외(초판). --keep-renewal 이면 _compact_rtms_v2 (갱신 포함, 2021-06 단절 없음)
STATE = os.path.join(DST, "_state.json")
COLS = ["aptSeq", "buildYear", "contractType", "dealMonth", "dealYear", "deposit", "excluUseAr", "floor",
        "monthlyRent", "sggCd", "_dealYmd", "_lastSeen"]
KEEP = ["sggCd", "aptSeq", "buildYear", "dealYear", "dealMonth", "deposit", "monthlyRent", "excluUseAr", "floor", "contractType"]


def load_state():
    if os.path.exists(STATE):
        with open(STATE, encoding="utf-8") as f:
            return json.load(f)
    return {"done": []}


def save_state(st):
    os.makedirs(DST, exist_ok=True)
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)


def compact_one(path, keep_renewal=False):
    d = pd.read_csv(path, encoding="utf-8-sig", usecols=lambda c: c in COLS, dtype=str, low_memory=False)
    if d.empty:
        return d
    newest = d.groupby("_dealYmd")["_lastSeen"].transform("max")
    d = d[d["_lastSeen"] == newest]
    if not keep_renewal:
        d = d[d["contractType"].fillna("").str.strip() != "갱신"]   # 주의: 신규/갱신 구분은 2021-06 신고제부터만 기록 → 제외하면 그 달에 단절
    for c in ("deposit", "monthlyRent", "excluUseAr", "floor", "buildYear", "dealYear", "dealMonth"):
        d[c] = pd.to_numeric(d[c].astype(str).str.replace(",", ""), errors="coerce")
    d["monthlyRent"] = d["monthlyRent"].fillna(0)
    d = d[(d["excluUseAr"] > 0) & d["deposit"].notna() & d["dealYear"].notna() & d["aptSeq"].notna()]
    d["contractType"] = d["contractType"].fillna("").str.strip()
    return d[KEEP]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sido", nargs="*", default=None)
    ap.add_argument("--max-seconds", type=float, default=150)
    ap.add_argument("--keep-renewal", action="store_true", help="갱신 계약 포함(정의를 전 기간 하나로) -> raw/_compact_rtms_v2")
    a = ap.parse_args()
    global DST, STATE
    if a.keep_renewal:
        DST = DST + "_v2"; STATE = os.path.join(DST, "_state.json")
    t0 = time.time()
    st = load_state()
    sidos = a.sido or sorted(os.listdir(SRC))
    sidos = [s for s in sidos if os.path.isdir(os.path.join(SRC, s))]
    n_done_now, remaining = 0, 0
    for sido in sidos:
        files = sorted(glob.glob(os.path.join(SRC, sido, "V006_*.csv")))
        out = os.path.join(DST, f"{sido}.csv")
        for f in files:
            key = os.path.relpath(f, SRC)
            if key in st["done"]:
                continue
            if time.time() - t0 > a.max_seconds:
                remaining += 1
                continue
            d = compact_one(f, a.keep_renewal)
            os.makedirs(DST, exist_ok=True)
            d.to_csv(out, mode="a", index=False, header=not os.path.exists(out), encoding="utf-8-sig")
            st["done"].append(key)
            save_state(st)
            n_done_now += 1
            print(f"- {key}: {len(d):,}행  ({time.time() - t0:.0f}s)", flush=True)
    print(f"이번 실행 {n_done_now}개 파일, 남은 파일 {remaining}개 -> {'done' if remaining == 0 else '다시 실행'}")


if __name__ == "__main__":
    main()
