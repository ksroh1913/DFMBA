"""F_v4 5단계: 부동산 유튜브 영상 제목 수집 (YouTube Data API v3, 채널 방식).
키: 01_깃허브원본\\.env 의 YOUTUBE_API_KEY 한 줄만 읽어 요청에만 씀 (화면·파일에 출력하지 않음).
1) 채널 찾기: 검색어 몇 개로 채널 검색(1회 100단위) → 구독자 수·개설일·설명으로 부동산 채널만
2) 채널마다 '업로드 목록' 전체를 받음(50개당 1단위)
출력: 02_데이터\\3_새자료\\유튜브_부동산제목_11-29\\{채널목록.csv, 영상제목.csv}
"""
import csv
import json
import os
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(EXP))
OUTD = os.path.join(ROOT, "02_데이터", "3_새자료", "유튜브_부동산제목_11-29")
os.makedirs(OUTD, exist_ok=True)


def read_key():
    with open(os.path.join(ROOT, "01_깃허브원본", ".env"), encoding="utf-8-sig") as f:
        for line in f:
            if line.strip().startswith("YOUTUBE_API_KEY"):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("YOUTUBE_API_KEY 줄이 없습니다")


KEY = read_key()
used = 0


def api(path, **params):
    global used
    params["key"] = KEY
    url = "https://www.googleapis.com/youtube/v3/" + path + "?" + urllib.parse.urlencode(params)
    for k in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                used += 100 if path == "search" else 1
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "ignore")
            if "quota" in msg.lower():
                raise SystemExit("하루 사용량 초과")
            if k == 2:
                raise SystemExit(f"요청 실패 {e.code}: {path}")   # 주소(키 포함)는 출력하지 않음
            time.sleep(2)


# 1) 채널 찾기
QUERIES = ["부동산 전망", "아파트 시장 분석", "부동산 투자 채널", "전세 월세 시장", "집값 전망"]
cands = {}
for q in QUERIES:
    tok = None
    for _ in range(2):                                   # 검색어당 2쪽(최대 100개)
        r = api("search", part="snippet", q=q, type="channel", maxResults=50, regionCode="KR", relevanceLanguage="ko", **({"pageToken": tok} if tok else {}))
        for it in r.get("items", []):
            cands[it["snippet"]["channelId"]] = it["snippet"]["title"]
        tok = r.get("nextPageToken")
        if not tok:
            break
ids = list(cands)
info = []
for i in range(0, len(ids), 50):
    r = api("channels", part="snippet,statistics,contentDetails", id=",".join(ids[i:i + 50]))
    for it in r.get("items", []):
        sn, st = it["snippet"], it.get("statistics", {})
        text = sn.get("title", "") + " " + sn.get("description", "")
        info.append({"channelId": it["id"], "채널": sn.get("title", ""), "개설일": sn.get("publishedAt", "")[:10],
                     "구독자": int(st.get("subscriberCount", 0) or 0), "영상수": int(st.get("videoCount", 0) or 0),
                     "uploads": it["contentDetails"]["relatedPlaylists"]["uploads"],
                     "부동산채널": any(w in text for w in ["부동산", "아파트", "집값", "청약", "전세", "월세", "재건축", "분양"])})
info = [c for c in info if c["부동산채널"] and c["구독자"] >= 30000]
info.sort(key=lambda c: -c["구독자"])
info = info[:40]
with open(os.path.join(OUTD, "채널목록.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=["채널", "channelId", "개설일", "구독자", "영상수", "uploads"])
    w.writeheader()
    for c in info:
        w.writerow({k: c[k] for k in w.fieldnames})
print(f"채널 {len(info)}개 선택 (후보 {len(cands)}개), 지금까지 사용량 {used}")

# 2) 업로드 목록 전체
rows = []
for c in info:
    tok, n = None, 0
    while True:
        r = api("playlistItems", part="snippet", playlistId=c["uploads"], maxResults=50, **({"pageToken": tok} if tok else {}))
        for it in r.get("items", []):
            sn = it["snippet"]
            rows.append({"채널": c["채널"], "channelId": c["channelId"], "게시일": sn.get("publishedAt", "")[:10], "제목": sn.get("title", "").replace("\n", " ")})
            n += 1
        tok = r.get("nextPageToken")
        if not tok or n >= 6000:
            break
    print(f"  {c['채널']}: {n}개", flush=True)
with open(os.path.join(OUTD, "영상제목.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=["채널", "channelId", "게시일", "제목"])
    w.writeheader()
    w.writerows(rows)
print(f"영상 {len(rows)}개 저장, 총 사용량 약 {used} (하루 한도 10,000)")
