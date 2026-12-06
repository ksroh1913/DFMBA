# -*- coding: utf-8 -*-
"""
[수집] 네이버 검색어 트렌드(DataLab) -> 월세 관련 검색 관심도 (사용자 추가 변수 V079·V080)

출처  NAVER API HUB  POST https://naverapihub.apigw.ntruss.com/search-trend/v1/search
      (2026-06-25 정식 출시. 개발자센터 구 방식 openapi.naver.com/v1/datalab/search 는 기존 신청자만 2027-06-30까지)
키    .env 에 NAVER_HUB_CLIENT_ID / NAVER_HUB_CLIENT_SECRET (API HUB)
      또는 NAVER_CLIENT_ID / NAVER_CLIENT_SECRET (구 개발자센터). 둘 다 있으면 HUB 우선.
제한  2016-01-01 부터, 요청당 키워드 그룹 5개·그룹당 키워드 20개, 월 50,000건(한시 무료)

무엇을 받나
  V079 전국 개념군 (요청 A·B)
    A. 월세_일반 / 전환압력 / 임차불안 / 월세부담지원 / 전세금융  -> 5개 그룹을 한 요청에 (상대 수준 비교 가능)
    B. 월세 vs 전세                                              -> 두 그룹을 한 요청에 (월세 검색 비중 산출용)
  V080 시도별 "<지역> 월세" 키워드군 (요청 C1~C4, 17개 그룹을 5·5·5·2 로 나눠 요청)

값의 성격 (반드시 읽을 것)
  ratio 는 절대 검색량이 아니라 **같은 요청 안의 최댓값을 100 으로 둔 상댓값**이다.
  같은 요청·같은 조회구간 안에서는 ratio = c × 실제검색량 (c 는 그 요청에 하나인 상수) 이므로
    - 한 계열의 로그차분·전년동월비·이동평균 대비 비율은 c 가 소거되어 조회구간과 무관 (미래정보 혼입 없음)
    - 같은 요청 안의 두 그룹 비율(월세/전세)도 c 가 소거되어 수준 비교 가능
    - 서로 다른 요청의 ratio 수준은 비교하면 안 된다
  조회구간을 늘려 다시 받으면 c 가 바뀌어 과거 ratio 가 통째로 다시 스케일된다. 그래서 이 수집기는
  save_raw 병합을 쓰지 않고 **매번 전 구간(2016-01~직전 완료월)을 받아 파일을 통째로 덮어쓴다.**
  재현용으로 raw/<동인>/_vintage/ 에 수집일자 스냅샷을 남긴다.

사용법
  python collect/collect_naver_trend.py                # 전국(V079) + 시도(V080) 수집
  python collect/collect_naver_trend.py --national     # 전국만
  python collect/collect_naver_trend.py --dry-run      # 요청 계획만 출력(호출 없음)
  python collect/collect_naver_trend.py --end 2026-09  # 조회 종료월 지정 (기본: 직전 완료월)

출력 (long 형식, utf-8-sig)
  raw/5_시장과열단기트리거/V079_네이버검색트렌드_전국.csv
      열: 요청ID, 그룹, 키워드, 연월, ratio, 조회시작, 조회종료, 수집일
  raw/5_시장과열단기트리거/V080_네이버검색트렌드_시도.csv
      열: 요청ID, 광역지자체, 키워드, 연월, ratio, 조회시작, 조회종료, 수집일
"""

import argparse
import calendar
import datetime as dt
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import load_env, raw_path  # noqa: E402

HUB_URL = "https://naverapihub.apigw.ntruss.com/search-trend/v1/search"
OLD_URL = "https://openapi.naver.com/v1/datalab/search"
START = "2016-01-01"

# --------------------------------------------------------------------------- 키워드 설계
# 전국 개념군 (요청 A). 가설: 월세 관련 검색이 늘면 임차 수요·전환 압력이 커져 월세 상승 (선행 신호)
NATIONAL_A = [
    ("월세_일반",      ["월세", "아파트 월세", "월세 시세", "월세 매물", "월세 계약", "월세 집"]),
    ("전환압력",       ["반전세", "준월세", "전월세전환율", "전세 월세 전환", "월세 전환", "전세에서 월세"]),
    ("임차불안",       ["전세사기", "역전세", "깡통전세", "보증금 미반환", "전세보증보험", "보증금 돌려받기"]),
    ("월세부담지원",   ["월세 지원", "청년 월세", "월세 대출", "월세 세액공제", "주거급여", "월세 환급"]),
    ("전세금융",       ["전세대출", "전세자금대출", "전세대출 금리", "버팀목 전세", "전세대출 한도", "전세대출 규제"]),
]
# 월세 vs 전세 (요청 B). 같은 요청이라 수준 비교 가능 -> 월세 검색 비중 = 월세/(월세+전세)
NATIONAL_B = [
    ("월세", ["월세"]),
    ("전세", ["전세"]),
]
# 시도별 (요청 C). 광역 이름이 모호한 곳(경기=경기, 광주=경기 광주시)은 도시명으로 대체
SIDO = [
    ("서울", ["서울 월세", "서울 아파트 월세", "강남 월세", "마포 월세", "노원 월세", "관악 월세"]),
    ("부산", ["부산 월세", "부산 아파트 월세", "해운대 월세", "서면 월세"]),
    ("대구", ["대구 월세", "대구 아파트 월세", "수성구 월세", "동성로 월세"]),
    ("인천", ["인천 월세", "인천 아파트 월세", "송도 월세", "부평 월세"]),
    ("광주", ["광주광역시 월세", "광주 아파트 월세", "광산구 월세", "첨단 월세", "상무지구 월세"]),
    ("대전", ["대전 월세", "대전 아파트 월세", "둔산 월세", "유성구 월세"]),
    ("울산", ["울산 월세", "울산 아파트 월세", "남구 울산 월세", "삼산동 월세"]),
    ("세종", ["세종 월세", "세종시 월세", "세종 아파트 월세"]),
    ("경기", ["수원 월세", "성남 월세", "용인 월세", "고양 월세", "화성 월세", "부천 월세", "안양 월세",
              "남양주 월세", "평택 월세", "동탄 월세", "판교 월세", "분당 월세", "일산 월세", "김포 월세", "하남 월세"]),
    ("강원", ["강원 월세", "춘천 월세", "원주 월세", "강릉 월세", "속초 월세"]),
    ("충북", ["충북 월세", "청주 월세", "충주 월세", "오창 월세"]),
    ("충남", ["충남 월세", "천안 월세", "아산 월세", "당진 월세", "서산 월세"]),
    ("전북", ["전북 월세", "전주 월세", "익산 월세", "군산 월세"]),
    ("전남", ["전남 월세", "여수 월세", "순천 월세", "목포 월세", "광양 월세", "나주 월세"]),
    ("경북", ["경북 월세", "포항 월세", "구미 월세", "경산 월세", "안동 월세"]),
    ("경남", ["경남 월세", "창원 월세", "김해 월세", "양산 월세", "진주 월세", "거제 월세"]),
    ("제주", ["제주 월세", "제주시 월세", "서귀포 월세", "제주 연세", "제주 아파트 월세"]),
]


# --------------------------------------------------------------------------- HTTP
def credentials():
    env = load_env()
    g = lambda k: env.get(k) or os.environ.get(k)  # noqa: E731
    if g("NAVER_HUB_CLIENT_ID") and g("NAVER_HUB_CLIENT_SECRET"):
        return HUB_URL, {"X-NCP-APIGW-API-KEY-ID": g("NAVER_HUB_CLIENT_ID"),
                         "X-NCP-APIGW-API-KEY": g("NAVER_HUB_CLIENT_SECRET")}
    if g("NAVER_CLIENT_ID") and g("NAVER_CLIENT_SECRET"):
        return OLD_URL, {"X-Naver-Client-Id": g("NAVER_CLIENT_ID"),
                         "X-Naver-Client-Secret": g("NAVER_CLIENT_SECRET")}
    raise SystemExit(".env 에 NAVER_HUB_CLIENT_ID / NAVER_HUB_CLIENT_SECRET (API HUB) 가 없습니다. "
                     "네이버클라우드 콘솔 > Services > Application Service > NAVER API HUB 에서 이용 신청 후 "
                     "Application 을 만들어 Client ID / Secret 을 받으세요 (계정 IAM 키는 안 됩니다).")


def post(url, headers, body, retries=4):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    hdr = dict(headers, **{"Content-Type": "application/json"})
    for i in range(retries):
        req = urllib.request.Request(url, data=data, headers=hdr, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")
            if e.code in (429, 500, 502, 503) and i < retries - 1:
                wait = 2 ** (i + 1)
                print(f"  ! HTTP {e.code} -> {wait}s 뒤 재시도: {msg[:120]}")
                time.sleep(wait)
                continue
            raise SystemExit(f"HTTP {e.code}: {msg[:400]}")
        except urllib.error.URLError as e:
            if i < retries - 1:
                time.sleep(2 ** (i + 1))
                continue
            raise SystemExit(f"연결 실패: {e.reason}")


def last_complete_month(today=None):
    today = today or dt.date.today()
    first = today.replace(day=1)
    prev = first - dt.timedelta(days=1)
    return prev.strftime("%Y-%m")


def month_end(ym):
    y, m = map(int, ym.split("-"))
    return f"{y:04d}-{m:02d}-{calendar.monthrange(y, m)[1]:02d}"


def chunks(seq, n=5):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


# --------------------------------------------------------------------------- 수집
def fetch(url, headers, req_id, groups, start, end, dry):
    body = {"startDate": start, "endDate": end, "timeUnit": "month",
            "keywordGroups": [{"groupName": g, "keywords": kws} for g, kws in groups]}
    print(f"- 요청 {req_id}: {[g for g, _ in groups]}  {start}~{end}")
    if dry:
        return []
    res = post(url, headers, body)
    rows = []
    for r in res.get("results", []):
        for p in r.get("data", []):
            rows.append((req_id, r["title"], "|".join(r["keywords"]), p["period"][:7], p["ratio"]))
    time.sleep(0.3)
    return rows


def write_csv(path, header, rows, vintage_tag):
    import csv
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    vdir = os.path.join(os.path.dirname(path), "_vintage")
    os.makedirs(vdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(path))[0]
    shutil.copyfile(path, os.path.join(vdir, f"{base}_{vintage_tag}.csv"))
    print(f"  -> {path} ({len(rows)}행), 스냅샷 _vintage/{base}_{vintage_tag}.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--national", action="store_true", help="전국(V079)만")
    ap.add_argument("--sido", action="store_true", help="시도(V080)만")
    ap.add_argument("--end", default=None, help="조회 종료월 YYYY-MM (기본: 직전 완료월)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    end_ym = a.end or last_complete_month()
    start, end = START, month_end(end_ym)
    today = dt.date.today().isoformat()
    tag = today.replace("-", "")
    url, headers = (None, None) if a.dry_run else credentials()
    do_nat = not a.sido or a.national
    do_sido = not a.national or a.sido

    if do_nat:
        rows = fetch(url, headers, "A", NATIONAL_A, start, end, a.dry_run)
        rows += fetch(url, headers, "B", NATIONAL_B, start, end, a.dry_run)
        if not a.dry_run:
            out = [(r[0], r[1], r[2], r[3], r[4], start, end, today) for r in rows]
            write_csv(raw_path("naver", "search_trend_national"),
                      ["요청ID", "그룹", "키워드", "연월", "ratio", "조회시작", "조회종료", "수집일"], out, tag)

    if do_sido:
        rows = []
        for i, part in enumerate(chunks(SIDO, 5), 1):
            rows += fetch(url, headers, f"C{i}", part, start, end, a.dry_run)
        if not a.dry_run:
            out = [(r[0], r[1], r[2], r[3], r[4], start, end, today) for r in rows]
            write_csv(raw_path("naver", "search_trend_sido"),
                      ["요청ID", "광역지자체", "키워드", "연월", "ratio", "조회시작", "조회종료", "수집일"], out, tag)

    n_req = (2 if do_nat else 0) + (4 if do_sido else 0)
    print(f"완료: 요청 {n_req}건 (월 한도 50,000건)")


if __name__ == "__main__":
    main()
