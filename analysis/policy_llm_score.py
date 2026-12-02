# -*- coding: utf-8 -*-
"""
정책 보도자료 LLM 초안 채점 — 정책기조지수 사건 목록 만들기 (금융빅데이터 4주차 방식: 설정 네 줄 + 응답 스키마 + 코드 검증)

입력  raw/_policy/press/text/<newsId>.json  (collect_policy_press.py text 의 출력: 본문 전문)
출력  raw/_policy/정책사건_LLM초안.csv      한 줄 = 사건 하나(한 발표의 한 수단). 사람이 검토할 열(검토상태·검토자·비고)이 비어 있다.
      raw/_policy/정책사건_LLM초안_판정.csv  보도자료별 판정(규칙 변경인지, 공급 대책인지, 이유)
      raw/_policy/press/llm_log.csv          호출 1회 = 1행 (시간·토큰·실패)
규칙  docs/정책기조지수_채점기준표_v1.md 를 프롬프트에 그대로 넣는다.
      - 수단·방향은 허용 값만 받는 스키마로 통제한다.
      - 강도는 모델이 매기지 않는다. 세 질문(대상·폭·구속)의 예/아니오만 받아 코드가 1~3 으로 계산한다.
      - 근거 문장이 본문에 실제로 있는지 코드가 확인한다(근거확인 열). 없으면 사람이 반드시 본다.
      - 같은 보도자료를 다시 채점하지 않는다(--replace 로 강제).
검토  정책사건_LLM초안.csv 를 열어 검토상태를 승인/제외/수정 으로 적고 값을 고친 뒤 저장하면,
      python analysis/policy_llm_score.py --agreement  로 LLM 초안과 사람 확정값의 일치율을 낸다.
      build_policy_index_v2.py --events raw/_policy/정책사건_LLM초안.csv 는 검토상태=승인·수정 행만 지수에 넣는다.
설정  .env 에 네 줄: LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, LLM_REASONING  (수업 4·5주차 .env 와 같은 항목)
사용  python analysis/policy_llm_score.py --limit 500    (429·5xx 는 자동으로 쉬었다 재시도)
      python analysis/policy_llm_score.py --limit 500 --replace --force   (프롬프트·본문이 바뀐 뒤 전부 다시)
      python analysis/policy_llm_score.py --one 156218315
      python analysis/policy_llm_score.py --agreement
"""
import argparse, csv, json, os, re, sys, time
from datetime import date
from typing import Literal, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import RAW_DIR, BASE_DIR, load_env  # noqa: E402

from pydantic import BaseModel, Field, ValidationError  # noqa: E402

POL = os.path.join(RAW_DIR, "_policy"); TXT = os.path.join(POL, "press", "text")
OUT = os.path.join(POL, "정책사건_LLM초안.csv"); VERDICT = os.path.join(POL, "정책사건_LLM초안_판정.csv"); LOG = os.path.join(POL, "press", "llm_log.csv")
RUBRIC_FILE = os.path.join(BASE_DIR, "docs", "정책기조지수_채점기준표_v2.md")
MAX_BODY = 30000          # 이보다 길면 쪽 단위로 나눠 여러 번 묻고 합친다(종합대책 PDF 누락 방지)
CHUNK = 24000
PROMPT_VER = "v3"
MERGED = os.path.join(POL, "정책사건_LLM초안_병합.csv")
COLS = ["발표일", "시행일", "수단", "방향", "강도", "제목", "월세_경로", "근거문장", "근거확인", "질문_대상넓음", "질문_폭큼", "질문_즉시구속",
        "출처URL", "newsId", "부처", "모델", "채점일", "검토상태", "검토자", "비고", "LLM_수단", "LLM_방향", "LLM_강도", "대책명", "프롬프트"]

SYSTEM = "너는 한국 주택정책 보도자료를 정해진 기준표에 따라 분류하는 분석가다. 보도자료에 적힌 내용만 근거로 삼고 추측하지 않는다. 반드시 JSON으로만 답한다."
TASK = """[할 일]
아래 [보도자료]를 [기준표]에 따라 분류한다.
- 규칙 변경이 없으면 is_rule_change=false, events=[] 로 답한다.
- 먼저 이 보도자료가 '새 규칙을 처음 발표'하는지, '이미 발표된 대책의 후속(시행령·입법예고·국무회의 의결·시행 안내·문답·점검회의·보도참고·재설명)'인지 가른다. 후속이면 is_followup=true, followup_of 에 원래 대책 이름(예: "6·27 대책")을 적고, 새로 바뀌는 수치·요건이 없으면 events=[] 로 둔다. 후속 자료 안에 원래 대책에 없던 새 수치·요건이 처음 나오면 그 부분만 사건으로 적는다.
- measure_name 에는 본문이 스스로 부르는 대책 이름(예: "6·17 대책", "'26년도 가계부채 관리방안")을 적고, 없으면 null.
- 기준표 2절의 '빼는 것'에 해당하면 사건으로 적지 않는다: 상가·오피스텔 등 주택 외 대상, 점검회의·관계장관회의 결과(새 수치가 없으면), 사업자·조합·PF 금융, 예산·지원금, 단속·조사, 통계 발표, 절차 간소화, 특정 상품 하나의 소폭 조정, 특정 계층 전용 제도.
- 세 질문이 모두 false 인 조치는 사건으로 적지 않는다(지수에 넣지 않는 소규모 조치).
- 수단 우선 규칙: 등록임대사업자·상생임대인·임차인 보호(전세보증 요건, 최우선변제, 임대인 의무, 임대차 신고)에 관한 조치는 세금·대출·보증 형식이어도 tool="임대차" 로 적는다.
- 제도가 처음 시행되는 날의 발표(신고제 시행, 등록임대 유형 폐지 시행, DSR 단계 시행 등)는 후속이 아니라 사건이다. 이미 적용 중인 규칙을 다시 안내하는 것만 후속이다.
- 종합대책·세법개정안처럼 여러 수단이 한 문서에 있으면 수단마다 사건을 하나씩, 빠짐없이 적는다. 세법개정안은 주택 관련 항목(종부세·양도세·취득세·등록임대 세제)만 본다.
- 한 발표가 여러 수단을 바꾸면 수단별로 사건을 나눈다. 같은 수단 안의 여러 규칙은 한 사건으로 묶는다.
- 투기과열지구·조정대상지역·토지거래허가구역의 지정·해제 자체는 사건으로 적지 않는다(따로 센다).
- 택지·신도시·정비사업·공공임대 공급 계획은 사건으로 적지 않고 supply=true 로만 표시한다.
- 강도는 적지 않는다. 대신 세 질문(q_scope, q_size, q_binding)에 발표 시점에 알 수 있던 정보만으로 예/아니오로 답한다.
  · q_scope 는 '전국 또는 수도권 전체의 일반 가계'에 적용될 때만 true. 특정 상품(디딤돌·버팀목 등 한 상품), 특정 계층(청년·신혼·전세사기 피해자), 특정 지역 일부, 사업자만 대상이면 false.
  · q_size 는 한도·세율·요건이 대략 20% 이상 바뀌거나 금지·전면 허용·제도 신설·폐지일 때만 true. 우대금리 소폭 조정, 한도 수백만 원 변경, 절차 간소화는 false.
- 정비사업 조합·건설사·임대사업자 등 사업자만 대상인 대출·보증은 가계 규칙이 아니므로 사건으로 적지 않는다.
- 본문이 "자세한 내용은 첨부 참고"뿐이고 규칙 내용이 없으면 is_rule_change=false 로 하되 reason 에 "본문 없음(첨부 참고)" 이라고 적는다.
- evidence 에는 방향과 강도를 정한 근거 문장을 [보도자료] 안에서 글자 그대로 한 군데만 옮긴다(20~200자). 요약하거나 바꿔 쓰지 않는다.
- effective_date 는 시행일이 날짜로 적혀 있을 때만 YYYY-MM-DD, 없으면 null.
- rent_path 는 이 조치가 월세에 닿는 길을 한 줄로 적는다(예: 전세대출 축소 → 월세 전환)."""


class ScoredEvent(BaseModel):
    tool: Literal["대출", "세제", "청약", "임대차"]
    direction: Literal["강화", "완화"]
    title: str = Field(max_length=120)
    q_scope: bool
    q_size: bool
    q_binding: bool
    evidence: str
    effective_date: Optional[str] = None
    rent_path: str = Field(max_length=120)


class ScoreResult(BaseModel):
    is_rule_change: bool
    is_followup: bool
    followup_of: Optional[str] = None
    measure_name: Optional[str] = None
    reason: str = Field(max_length=300)
    supply: bool
    events: list[ScoredEvent] = Field(max_length=4)


def intensity(q_scope, q_size, q_binding):
    """세 질문 '예' 개수. 0 이면 사건이 아니다(기준표 v2 5절) → 호출한 쪽에서 버린다."""
    return int(q_scope) + int(q_size) + int(q_binding)


def squash(s): return re.sub(r"\s+", "", s or "")


def unrepeat(text):
    """한글 문서를 PDF 로 바꿀 때 같은 글자 묶음이 3~4번 겹쳐 뽑히는 현상을 접는다. ('홍석린홍석린홍석린홍석린' → '홍석린')"""
    text = re.sub(r"(\S{2,20}?)\1{2,}", r"\1", text)          # 띄어쓰기 없는 반복
    return re.sub(r"((?:\S+ ){1,6})\1{2,}", r"\1", text)      # 낱말 묶음 반복


def norm(s): return re.sub(r"[^0-9A-Za-z가-힣]", "", s or "")   # 기호·공백·따옴표 차이는 무시


def evidence_grade(evidence, body):
    """근거 문장이 본문에 있는가. '있음'(그대로 또는 기호 차이만) / '거의 있음'(12자 조각의 80% 이상이 본문에 있음) / '본문에 없음'. 의미가 맞는지는 사람이 확인한다."""
    e, b = norm(evidence), norm(body)
    if len(e) < 10: return "본문에 없음"
    if e in b: return "있음"
    pieces = [e[i:i + 12] for i in range(0, max(1, len(e) - 11), 6)]
    hit = sum(1 for pc in pieces if pc in b) / len(pieces)
    return "거의 있음" if hit >= 0.8 else "본문에 없음"


def evidence_ok(evidence, body): return evidence_grade(evidence, body) == "있음"


def valid_date(s):
    try: return date.fromisoformat(s).isoformat() if s else ""
    except ValueError: return ""


def rubric_text():
    if not os.path.exists(RUBRIC_FILE):
        sys.exit(f"채점 기준표가 없습니다: {RUBRIC_FILE}")
    t = open(RUBRIC_FILE, encoding="utf-8").read()
    # 절차·기록 항목(8·7절)은 모델에게 필요 없으니 1~6절·9절만 넣는다
    keep = []
    for sec in re.split(r"(?m)^## ", t):
        if sec[:1].isdigit() and sec[0] in "123456" or sec.startswith("9."):
            keep.append("## " + sec)
    return "[기준표]\n" + "\n".join(keep)


def client_and_model():
    env = load_env(); need = ["LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"]
    missing = [k for k in need if not (env.get(k) or os.environ.get(k))]
    if missing: sys.exit(".env 에 다음 항목이 없습니다: " + ", ".join(missing) + "  (금융빅데이터 4주차 .env 의 네 줄과 같습니다)")
    from openai import OpenAI
    g = lambda k, d="": env.get(k) or os.environ.get(k, d)
    return OpenAI(base_url=g("LLM_BASE_URL"), api_key=g("LLM_API_KEY"), timeout=45.0, max_retries=0), g("LLM_MODEL"), g("LLM_REASONING", "low")


def log(task, model, ok, started, tokens="", error=""):
    new = not os.path.exists(LOG)
    with open(LOG, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(["시각", "작업", "모델", "성공", "ms", "토큰", "오류"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), task, model, int(ok), int((time.time() - started) * 1000), tokens, error[:200]])


class LLMError(Exception): pass


def split_body(body):
    """MAX_BODY 보다 긴 본문을 문단 경계에서 CHUNK 크기로 나눈다."""
    if len(body) <= MAX_BODY: return [body]
    parts, cur = [], ""
    for para in re.split(r"(?<=[.다\]\)])\s{2,}|\n{2,}", body):
        if len(cur) + len(para) > CHUNK and cur: parts.append(cur); cur = ""
        cur += para + " "
    if cur.strip(): parts.append(cur)
    return parts


def merge_results(results):
    """나눠 물은 답을 합친다: 규칙 변경은 하나라도 있으면, 사건은 수단별로 강도가 높은 쪽을 남긴다."""
    base = results[0]
    if len(results) == 1: return base
    best = {}
    for r in results:
        for ev in r.events:
            k = (ev.tool, ev.direction)
            if k not in best or intensity(ev.q_scope, ev.q_size, ev.q_binding) > intensity(best[k].q_scope, best[k].q_size, best[k].q_binding): best[k] = ev
    base.is_rule_change = any(r.is_rule_change for r in results); base.supply = any(r.supply for r in results)
    base.is_followup = all(r.is_followup for r in results)
    base.measure_name = next((r.measure_name for r in results if r.measure_name), None)
    base.reason = " / ".join(dict.fromkeys(r.reason for r in results))[:300]
    base.events = list(best.values())[:4]
    return base


def run(client, model, reasoning, rubric, doc):
    body = unrepeat(doc["본문"]); parts = split_body(body)
    if len(parts) > 1: print(f"    긴 본문 {len(body):,}자 → {len(parts)}조각", flush=True)
    results = []
    for i, part in enumerate(parts):
        tag = f" (전체 {len(parts)}조각 중 {i + 1}번째 — 이 조각에 있는 내용만 답한다)" if len(parts) > 1 else ""
        results.append(run_once(client, model, reasoning, rubric, doc, part, tag))
        if len(parts) > 1: time.sleep(2)
    return merge_results(results)


def run_once(client, model, reasoning, rubric, doc, body, tag=""):
    user = f"{rubric}\n\n{TASK}\n\n[보도자료]{tag}\n부처: {doc['부처']}\n발표일: {doc['날짜']}\n제목: {doc['제목']}\n본문:\n{body[:MAX_BODY]}"
    started = time.time()
    for attempt in range(6):                       # 분당 한도(429)에 걸리면 65초 쉬고 다시, 최대 5번
        try:
            resp = client.chat.completions.create(
                model=model, temperature=0.0, max_tokens=1500, reasoning_effort=reasoning,
                response_format={"type": "json_schema", "json_schema": {"name": "ScoreResult", "schema": ScoreResult.model_json_schema()}},
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])
            break
        except Exception as e:
            msg = str(e)
            if "429" in msg and attempt < 5:
                print(f"    한도(429) — 65초 쉬고 다시 ({attempt + 1}/5)", flush=True); time.sleep(65); continue
            if ("Timeout" in type(e).__name__ or "timed out" in msg) and attempt < 4:
                print(f"    응답 없음(45초) — 다시 ({attempt + 1}/4)", flush=True); time.sleep(3); continue
            if re.search(r"50[0-9]|overloaded|UNAVAILABLE", msg) and attempt < 5:
                print(f"    서버 혼잡(5xx) — {15 * (attempt + 1)}초 쉬고 다시 ({attempt + 1}/5)", flush=True); time.sleep(15 * (attempt + 1)); continue
            log("score", model, False, started, error=f"{type(e).__name__}: {e}")
            raise LLMError("한도 초과(429)가 계속됩니다 — 하루 한도일 수 있으니 내일 다시 실행" if "429" in msg else f"호출 실패: {type(e).__name__}")
    answer = resp.choices[0].message.content; tokens = getattr(resp.usage, "total_tokens", "")
    if not answer or resp.choices[0].finish_reason == "length":
        log("score", model, False, started, tokens, "응답 없음/잘림"); raise LLMError("응답이 없거나 잘렸습니다")
    try:
        parsed = ScoreResult.model_validate_json(answer)
    except ValidationError:
        log("score", model, False, started, tokens, "스키마 불일치"); raise LLMError("응답이 스키마에 맞지 않습니다")
    log("score", model, True, started, tokens)
    return parsed


def read_rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8-sig", newline=""))) if os.path.exists(path) else []


def write_rows(path, rows, cols):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def score(args):
    rubric = rubric_text(); client, model, reasoning = client_and_model()
    rows = read_rows(OUT); verdicts = read_rows(VERDICT)
    done_ids = {r["newsId"] for r in verdicts if (not args.replace or args.all) or r.get("프롬프트", "") == PROMPT_VER}   # --replace: 옛 프롬프트로 채점한 것만 다시, --all: 전부
    files = sorted(os.listdir(TXT)) if os.path.isdir(TXT) else []
    if not files: sys.exit(f"본문 파일이 없습니다: {TXT}  — 먼저 collect_policy_press.py text 를 실행하세요")
    targets = [args.one + ".json"] if args.one else ([i + ".json" for i in args.ids] if args.ids else [f for f in files if f.endswith(".json") and ((args.replace and args.all) or f[:-5] not in done_ids)])
    n = 0
    for f in targets[: args.limit]:
        doc = json.load(open(os.path.join(TXT, f), encoding="utf-8")); nid = doc["newsId"]
        reviewed = [r for r in rows if r["newsId"] == nid and r["검토상태"].strip()]
        if reviewed and not args.force:
            print(f"  {nid} 건너뜀 — 사람이 검토한 행이 있음"); continue
        try:
            res = run(client, model, reasoning, rubric, doc)
        except LLMError as e:
            print(f"  {nid} 실패: {e}"); 
            if "한도" in str(e): break
            continue
        rows = [r for r in rows if r["newsId"] != nid]; verdicts = [v for v in verdicts if v["newsId"] != nid]
        today = date.today().isoformat()
        dropped = 0
        for ev in (res.events if res.is_rule_change else []):
            d = 1 if ev.direction == "강화" else -1; s = intensity(ev.q_scope, ev.q_size, ev.q_binding)
            if s == 0: dropped += 1; continue                       # 세 질문 모두 아니오 → 사건 아님
            rows.append(dict(발표일=doc["날짜"], 시행일=valid_date(ev.effective_date), 수단=ev.tool, 방향=d, 강도=s, 제목=ev.title, 월세_경로=ev.rent_path,
                             근거문장=ev.evidence, 근거확인=min((evidence_grade(ev.evidence, doc["본문"]), evidence_grade(ev.evidence, unrepeat(doc["본문"]))), key=["있음", "거의 있음", "본문에 없음"].index), 질문_대상넓음=int(ev.q_scope), 질문_폭큼=int(ev.q_size), 질문_즉시구속=int(ev.q_binding),
                             출처URL=doc["url"], newsId=nid, 부처=doc["부처"], 모델=model, 채점일=today, 검토상태="", 검토자="", 비고=("후속자료 안의 새 규칙" if res.is_followup else ""), LLM_수단=ev.tool, LLM_방향=d, LLM_강도=s, 대책명=res.measure_name or "", 프롬프트=PROMPT_VER))
        n_ev = (len(res.events) - dropped) if res.is_rule_change else 0
        verdicts.append(dict(newsId=nid, 발표일=doc["날짜"], 부처=doc["부처"], 제목=doc["제목"], 규칙변경=int(res.is_rule_change), 후속자료=int(res.is_followup), 원대책=res.followup_of or "", 대책명=res.measure_name or "", 공급대책=int(res.supply), 사건수=n_ev, 강도0제외=dropped, 이유=res.reason, url=doc["url"], 모델=model, 채점일=today, 프롬프트=PROMPT_VER))
        n += 1
        print(f"  {nid} {doc['날짜']} {doc['부처']} | {doc['제목'][:40]} → {'규칙 변경 ' + str(n_ev) + '건' if res.is_rule_change else '제외'}{' · 후속(' + (res.followup_of or '') + ')' if res.is_followup else ''}{' · 공급' if res.supply else ''}{' · 강도0 제외 ' + str(dropped) if dropped else ''}")
        rows.sort(key=lambda r: (r["발표일"], r["newsId"], r["수단"])); verdicts.sort(key=lambda r: (r["발표일"], r["newsId"]))
        vcols = list(dict.fromkeys(k for v in verdicts for k in v.keys()))
        write_rows(OUT, rows, COLS); write_rows(VERDICT, verdicts, vcols)
        time.sleep(args.sleep)
    left = len([f for f in files if f.endswith(".json") and f[:-5] not in {v['newsId'] for v in verdicts}])
    print(f"끝: 이번에 {n}건 채점, 사건 {len(rows)}행, 아직 안 한 보도자료 {left}건")


def merge(args):
    """대책 단위 병합: 같은 수단·같은 방향이고 발표일이 3일 안에 이어지는 사건을 하나로. 강도는 최대, 제목·근거는 강도 최대 행의 것, newsId 는 모두 적는다."""
    rows = read_rows(OUT)
    if not rows: sys.exit("사건 파일이 없습니다")
    from datetime import date as _d
    rows.sort(key=lambda r: (r["수단"], r["방향"], r["발표일"]))
    groups, cur = [], []
    for r in rows:
        if cur and (r["수단"], r["방향"]) == (cur[-1]["수단"], cur[-1]["방향"]) and (_d.fromisoformat(r["발표일"]) - _d.fromisoformat(cur[-1]["발표일"])).days <= 3:
            cur.append(r)
        else:
            if cur: groups.append(cur)
            cur = [r]
    if cur: groups.append(cur)
    out = []
    for g in groups:
        g.sort(key=lambda r: (-int(r["강도"]), r["근거확인"] != "있음", r["발표일"]))
        top = dict(g[0]); top["발표일"] = min(r["발표일"] for r in g)
        top["newsId"] = ";".join(dict.fromkeys(r["newsId"] for r in g)); top["부처"] = ";".join(dict.fromkeys(r["부처"] for r in g))
        top["대책명"] = next((r["대책명"] for r in g if r.get("대책명")), "")
        top["비고"] = (top.get("비고", "") + f" 병합 {len(g)}건").strip() if len(g) > 1 else top.get("비고", "")
        out.append(top)
    out.sort(key=lambda r: (r["발표일"], r["수단"]))
    write_rows(MERGED, out, COLS)
    print(f"사건 {len(rows)}행 → 대책 단위 {len(out)}행 ({MERGED})")
    from collections import Counter
    print("수단별:", dict(Counter(r["수단"] for r in out)), "강도별:", dict(Counter(r["강도"] for r in out)))


def agreement(args):
    rows = read_rows(OUT)
    rev = [r for r in rows if r["검토상태"].strip()]
    ok = [r for r in rev if r["검토상태"] in ("승인", "수정")]
    rej = [r for r in rev if r["검토상태"] == "제외"]
    same = lambda a, b: sum(1 for r in ok if str(r[a]) == str(r[b]))
    print(f"LLM 사건 {len(rows)}행 · 검토 {len(rev)} (승인·수정 {len(ok)}, 제외 {len(rej)}) · 근거 문장 없음 {sum(1 for r in rows if r['근거확인'] != '있음')}")
    if ok:
        print(f"승인·수정 가운데 LLM 값 그대로: 수단 {100*same('수단','LLM_수단')/len(ok):.0f}% · 방향 {100*same('방향','LLM_방향')/len(ok):.0f}% · 강도 {100*same('강도','LLM_강도')/len(ok):.0f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=10); ap.add_argument("--one"); ap.add_argument("--replace", action="store_true", help="이미 채점한 것도 다시")
    ap.add_argument("--force", action="store_true", help="사람이 검토한 행이 있어도 덮어씀"); ap.add_argument("--all", action="store_true", help="--replace 와 함께: 현재 프롬프트로 채점한 것까지 전부 다시"); ap.add_argument("--ids", nargs="*", help="이 newsId 들만 (다시) 채점"); ap.add_argument("--sleep", type=float, default=4.0, help="호출 사이 쉬는 초(무료 등급 분당 한도 대비 기본 4초)"); ap.add_argument("--agreement", action="store_true"); ap.add_argument("--merge", action="store_true", help="채점 결과를 대책 단위로 병합 → 정책사건_LLM초안_병합.csv")
    a = ap.parse_args()
    if a.agreement: agreement(a)
    elif a.merge: merge(a)
    else: score(a)


if __name__ == "__main__":
    main()
