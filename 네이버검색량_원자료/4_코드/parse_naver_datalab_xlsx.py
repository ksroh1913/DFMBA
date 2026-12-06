# -*- coding: utf-8 -*-
"""
[수집 대체] 네이버 데이터랩 웹(검색어트렌드)에서 내려받은 엑셀 -> API 수집기와 같은 raw CSV (V079·V080)

API HUB 는 결제수단 등록이 필요해, 데이터랩 웹 화면(https://datalab.naver.com/keyword/trendSearch.naver)에서
같은 키워드군을 조회해 엑셀로 내려받은 뒤 이 스크립트로 변환한다. 키워드 설계는 collect/collect_naver_trend.py
의 목록을 그대로 가져와 쓰므로(한 곳만 고치면 됨), 웹 입력용 안내문도 그 목록에서 만든다.

순서
  1) python collect/parse_naver_datalab_xlsx.py --guide
       -> raw/5_시장과열단기트리거/_datalab_xlsx/입력가이드.txt  (조회 6건의 주제어·검색어를 붙여넣기 형태로)
  2) 데이터랩 웹에서 안내문대로 6번 조회(기간 직접입력 2016-01-01 ~ 직전 완료월 말일, 범위 월간, 기기·성별·연령 전체)
     -> 결과 아래 '다운로드' 로 엑셀 저장 -> 파일명을 A.xlsx / B.xlsx / C1.xlsx ~ C4.xlsx 로 바꿔
        raw/5_시장과열단기트리거/_datalab_xlsx/ 에 넣는다 (.csv 도 됨)
  3) python collect/parse_naver_datalab_xlsx.py
       -> raw/5_시장과열단기트리거/V079_네이버검색트렌드_전국.csv, V080_네이버검색트렌드_시도.csv (+ _vintage 스냅샷)

엑셀 형식은 '날짜' 가 든 머리글 행을 찾아 그 아래를 읽는다(머리글 위의 안내 행 수는 상관없음).
값의 성격(요청 안 최댓값=100 상댓값, 수준은 쓰지 않음)은 collect_naver_trend.py 설명과 같다.
"""

import argparse
import csv
import datetime as dt
import glob
import os
import re
import shutil
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import raw_path  # noqa: E402
from collect.collect_naver_trend import NATIONAL_A, NATIONAL_B, SIDO, START, last_complete_month, month_end  # noqa: E402

XLSX_DIR = os.path.join(os.path.dirname(raw_path("naver", "search_trend_national")), "_datalab_xlsx")

REQUESTS = {"A": NATIONAL_A, "B": NATIONAL_B}
for i, part in enumerate([SIDO[k:k + 5] for k in range(0, len(SIDO), 5)], 1):
    REQUESTS[f"C{i}"] = part
KEYWORDS = {g: "|".join(k) for req in REQUESTS.values() for g, k in req}


def norm(s):
    return re.sub(r"\s+", "", str(s)).strip().lower()


# --------------------------------------------------------------------------- 안내문
def write_guide(end):
    os.makedirs(XLSX_DIR, exist_ok=True)
    p = os.path.join(XLSX_DIR, "입력가이드.txt")
    lines = ["네이버 데이터랩 > 검색어트렌드 (https://datalab.naver.com/keyword/trendSearch.naver)",
             f"공통 설정: 기간 '직접입력' {START} ~ {end} / 범위 '월간' / 기기·성별·연령 '전체'",
             "조회마다 주제어 칸에 아래 이름을, 검색어 칸에 쉼표로 이어진 검색어를 그대로 붙여넣고 '네이버 검색 데이터 조회'",
             "결과 아래 '다운로드' 로 엑셀 저장 -> 파일명을 조회 번호(A.xlsx, B.xlsx, C1.xlsx ...)로 바꿔 이 폴더에 저장", ""]
    for req, groups in REQUESTS.items():
        lines.append(f"===== 조회 {req}  ({len(groups)}개 주제어) =====")
        for i, (g, kws) in enumerate(groups, 1):
            lines.append(f"주제어{i}: {g}")
            lines.append(f"  검색어: {', '.join(kws)}")
        lines.append("")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"-> {p}")


# --------------------------------------------------------------------------- 파일 읽기
def read_table(path):
    """'날짜' 머리글 행을 찾아 (연월, 그룹명 -> ratio) 긴 형식으로 돌려준다."""
    if path.lower().endswith(".csv"):
        raw = pd.read_csv(path, header=None, encoding="utf-8-sig", dtype=str)
    else:
        raw = pd.read_excel(path, header=None, dtype=str)
    hdr = None
    for i in range(min(len(raw), 40)):
        cells = [norm(c) for c in raw.iloc[i].tolist()]
        if any(c in ("날짜", "date", "period") for c in cells):
            hdr = i
            break
    if hdr is None:
        raise SystemExit(f"{os.path.basename(path)}: '날짜' 머리글 행을 찾지 못했습니다. 파일 앞부분을 확인하세요.")
    head = raw.iloc[hdr].tolist()
    # 데이터랩 웹 엑셀은 그룹마다 '날짜 | 그룹명' 쌍이 반복된다 (날짜, 월세_일반, 날짜, 전환압력, ...).
    # 그룹 열마다 바로 왼쪽의 날짜 열을 짝지어 읽는다 (API 형식처럼 날짜 열이 하나뿐이어도 동작).
    pairs, date_col = [], None
    for j, c in enumerate(head):
        if pd.isna(c) or not str(c).strip():
            continue
        if norm(c) in ("날짜", "date", "period"):
            date_col = j
        elif date_col is not None:
            pairs.append((date_col, j, str(c).strip()))
    if not pairs:
        raise SystemExit(f"{os.path.basename(path)}: 그룹 열을 찾지 못했습니다.")
    body = raw.iloc[hdr + 1:]
    rows = []
    for _, r in body.iterrows():
        for dcol, vcol, name in pairs:
            d, v = r.iloc[dcol], r.iloc[vcol]
            if pd.isna(d) or pd.isna(v) or not str(d).strip() or not str(v).strip():
                continue
            ym = pd.to_datetime(str(d).strip(), errors="coerce")
            if pd.isna(ym):
                continue
            rows.append((name, ym.strftime("%Y-%m"), float(str(v).replace(",", ""))))
    return rows


def match_group(name, expected):
    """엑셀 열 이름을 설계 그룹명과 맞춘다(공백·대소문자 무시, 부분 일치 허용)."""
    n = norm(name)
    for g in expected:
        if norm(g) == n:
            return g
    for g in expected:
        if norm(g) in n or n in norm(g):
            return g
    return None


def write_csv(path, header, rows, tag):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    vdir = os.path.join(os.path.dirname(path), "_vintage")
    os.makedirs(vdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(path))[0]
    shutil.copyfile(path, os.path.join(vdir, f"{base}_{tag}.csv"))
    print(f"-> {path} ({len(rows)}행), 스냅샷 _vintage/{base}_{tag}.csv")


# --------------------------------------------------------------------------- 변환
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guide", action="store_true", help="웹 입력 안내문만 생성")
    ap.add_argument("--end", default=None, help="조회 종료월 YYYY-MM (기본: 직전 완료월)")
    a = ap.parse_args()
    end = month_end(a.end or last_complete_month())
    if a.guide:
        write_guide(end)
        return

    today = dt.date.today().isoformat()
    tag = today.replace("-", "")
    nat, sido, missing = [], [], []
    for req, groups in REQUESTS.items():
        files = sorted(glob.glob(os.path.join(XLSX_DIR, f"{req}.*")) + glob.glob(os.path.join(XLSX_DIR, f"{req}_*.*")))
        files = [f for f in files if f.lower().endswith((".xlsx", ".xls", ".csv"))]
        if not files:
            missing.append(req)
            continue
        rows = read_table(files[0])
        expected = [g for g, _ in groups]
        found, unmatched = set(), set()
        for name, ym, ratio in rows:
            g = match_group(name, expected)
            if g is None:
                unmatched.add(name)
                continue
            found.add(g)
            rec = (req, g, KEYWORDS[g], ym, ratio, START, end, today)
            (sido if req.startswith("C") else nat).append(rec)
        lack = [g for g in expected if g not in found]
        print(f"- 조회 {req}: {os.path.basename(files[0])} -> {len(rows)}셀, 그룹 {sorted(found)}"
              + (f", 못 맞춘 열 {sorted(unmatched)}" if unmatched else "")
              + (f", 빠진 그룹 {lack}" if lack else ""))
    if missing:
        print(f"! 파일이 없는 조회: {missing}  ({XLSX_DIR} 에 {', '.join(m + '.xlsx' for m in missing)})")

    hdr_n = ["요청ID", "그룹", "키워드", "연월", "ratio", "조회시작", "조회종료", "수집일"]
    hdr_s = ["요청ID", "광역지자체", "키워드", "연월", "ratio", "조회시작", "조회종료", "수집일"]
    if nat:
        write_csv(raw_path("naver", "search_trend_national"), hdr_n, sorted(nat), tag)
    if sido:
        write_csv(raw_path("naver", "search_trend_sido"), hdr_s, sorted(sido), tag)
    if not nat and not sido:
        raise SystemExit("변환할 파일이 없습니다. --guide 로 안내문을 만들고 엑셀을 먼저 내려받으세요.")


if __name__ == "__main__":
    main()
