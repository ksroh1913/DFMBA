# -*- coding: utf-8 -*-
"""강도 v4 재채점용 사건 요약: 제목·대책명·근거문장 + 본문의 수치 문장 + 시행 시점 문장"""
import csv, json, os, re
POL = "raw/_policy"
KW = {"대출": "LTV|DTI|DSR|대출|한도|보증|주담대|차주", "세제": "세율|과세|공제|세액|종부세|양도세|취득세|재산세|공시|공정시장|중과|비과세",
      "청약": "청약|전매|분양|가점|추첨|특별공급|거주의무|재건축|당첨", "임대차": "임대|임차|갱신|전월세|보증금|상한|신고|등록"}
NUM = re.compile(r"\d+(\.\d+)?\s*(%p|%|억|만원|천만|년|개월|배|세대|호)")
BIND = re.compile(r"(시행|적용|부터|국회|법률|법 개정|개정안|입법예고|공포|의결)")
def sents(body):
    s = re.split(r"(?<=[다\.])\s+|\n+", body or "")
    return [re.sub(r"\s+", " ", x).strip() for x in s if 15 <= len(x.strip()) <= 260]
def cut(t, n): return t if len(t) <= n else t[:n] + "…"
rows = list(csv.DictReader(open(f"{POL}/정책사건_확정.csv", encoding="utf-8-sig")))
out = []
for i, x in enumerate(rows):
    p = f"{POL}/press/text/{x['newsId']}.json"
    body = json.load(open(p, encoding="utf-8")).get("본문", "") if os.path.exists(p) else ""
    ss = sents(body); kw = re.compile(KW[x["수단"]])
    ev = set(re.findall(r"[가-힣A-Za-z]{2,}", x["근거문장"]))
    num = [s for s in ss if NUM.search(s) and kw.search(s) and s not in x["근거문장"]]
    num.sort(key=lambda s: -len(ev & set(re.findall(r"[가-힣A-Za-z]{2,}", s))))
    bind = [s for s in ss if BIND.search(s) and re.search(r"\d", s)][:1]
    out.append(dict(i=i, 수단=x["수단"], 방향=x["방향"], 발표일=x["발표일"], 시행일=x["시행일"], 부처=x["부처"], 제목=cut(x["제목"], 90),
                    대책명=x["대책명"], 근거=cut(x["근거문장"], 220), 수치=[cut(s, 160) for s in num[:2]], 시행단서=[cut(s, 140) for s in bind],
                    본문=bool(body), 옛답=[x["질문_대상넓음"], x["질문_폭큼"], x["질문_즉시구속"]]))
json.dump(out, open(f"{POL}/강도재채점_v4/packets.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print(len(out), "본문 없음", sum(not o["본문"] for o in out))
