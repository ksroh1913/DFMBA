# -*- coding: utf-8 -*-
"""
강도 기준 v4 교차 확인용 — 같은 기준(강도기준_v4.md 2·3절)과 같은 사건 요약(packets.json)을 LLM(.env 의 LLM_* 설정, 기존 policy_llm_score.py 와 같은 방식)에 넣어
세 질문(Q1 대상 넓음, Q2 폭 큼, Q3 즉시 구속)을 다시 답하게 하고, 1차 채점(강도_v4.csv)과의 문항별 일치율·카파를 낸다.
실행  python raw/_policy/강도재채점_v4/gemini_rescore_v4.py [--limit N]
출력  raw/_policy/강도재채점_v4/강도_v4_llm.csv, 화면에 일치율
이 스크립트는 강도_v4.csv 를 바꾸지 않는다. 결과가 다르면 다른 사건만 사람이 다시 본다.
"""
import argparse, csv, json, os, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from policy_llm_score import client_and_model   # .env 의 LLM_BASE_URL·LLM_API_KEY·LLM_MODEL·LLM_REASONING 사용 (키는 출력하지 않음)


def rubric():
    t = open(os.path.join(HERE, "강도기준_v4.md"), encoding="utf-8").read()
    secs = re.split(r"(?m)^## ", t)
    return "\n".join("## " + s for s in secs if s[:2] in ("2.", "3."))


PROMPT = """너는 한국 부동산 정책 보도자료를 읽고 정해진 기준으로 세 질문에 답하는 채점자다. 기준 밖의 판단을 더하지 마라.
{rubric}

[사건]
수단: {수단} / 방향: {방향} / 발표일: {발표일} / 시행일(기록): {시행일}
제목: {제목} / 대책명: {대책명}
근거문장: {근거}
수치 문장: {수치}
시행 관련 문장: {시행단서}

JSON 한 줄로만 답하라: {{"Q1": 0또는1, "Q2": 0또는1, "Q3": 0또는1, "근거": "질문별 판단 근거 한 줄"}}"""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    cli, model, reasoning = client_and_model()
    P = json.load(open(os.path.join(HERE, "packets.json"), encoding="utf-8"))
    if a.limit: P = P[:a.limit]
    R = rubric(); out = []
    for p in P:
        msg = PROMPT.format(rubric=R, 수단=p["수단"], 방향=p["방향"], 발표일=p["발표일"], 시행일=p["시행일"] or "미기재", 제목=p["제목"],
                            대책명=p.get("대책명", ""), 근거=p["근거"], 수치=" / ".join(p.get("수치", [])), 시행단서=" / ".join(p.get("시행단서", [])))
        err = ""
        for k in range(3):
            try:
                r = cli.chat.completions.create(model=model, temperature=0.0, max_tokens=400, reasoning_effort=reasoning,
                                                messages=[{"role": "user", "content": msg}])
                j = json.loads(re.search(r"\{.*\}", r.choices[0].message.content, re.S).group(0)); break
            except Exception as e:
                j = None; time.sleep(2 * (k + 1)); err = str(e)[:120]
        if j is None: out.append(dict(행=p["i"], Q1="", Q2="", Q3="", 근거="실패: " + err)); continue
        out.append(dict(행=p["i"], Q1=int(j["Q1"]), Q2=int(j["Q2"]), Q3=int(j["Q3"]), 근거=j.get("근거", "")))
        print(p["i"], out[-1]["Q1"], out[-1]["Q2"], out[-1]["Q3"], flush=True)
    with open(os.path.join(HERE, "강도_v4_llm.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["행", "Q1", "Q2", "Q3", "근거"]); w.writeheader(); w.writerows(out)
    base = {int(r["행"]): r for r in csv.DictReader(open(os.path.join(HERE, "강도_v4.csv"), encoding="utf-8-sig"))}
    ok = [o for o in out if o["Q1"] != ""]
    for q, c in (("Q1", "Q1_대상넓음"), ("Q2", "Q2_폭큼"), ("Q3", "Q3_즉시구속")):
        x = [int(base[o["행"]][c]) for o in ok]; y = [o[q] for o in ok]; n = len(ok)
        po = sum(i == j for i, j in zip(x, y)) / n; pa, pb = sum(x) / n, sum(y) / n; pe = pa * pb + (1 - pa) * (1 - pb)
        print(f"{q}: n={n} 일치 {po:.2f} 카파 {(po - pe) / (1 - pe) if pe < 1 else float('nan'):.2f}")
    s1 = [max(1, sum(int(base[o['행']][c]) for c in ('Q1_대상넓음', 'Q2_폭큼', 'Q3_즉시구속'))) for o in ok]
    s2 = [max(1, o["Q1"] + o["Q2"] + o["Q3"]) for o in ok]
    print(f"강도 일치 {sum(i == j for i, j in zip(s1, s2))}/{len(ok)}")


if __name__ == "__main__":
    main()
