"""단계별 자동 채점 (2026-10-23 사용자 승인). 정답 근거표 data/eval/gold.yaml 기준.

질문마다 정답 근거 노드가
  1. 입구 : 시작 노드(이름 + 벡터)에 잡혔나
  2. 도착 : 따라가기로 도착했나
  3. 근거 : 답변 LLM 에 보낼 근거 청크에 들어갔나
  4. 답   : 답변이 근거로 인용했나 (--answer 일 때만, 답변 LLM 토큰 사용)
1~3 은 답변 LLM 없이 잰다. 질문 준비 결과는 data/eval/prep_cache.json 에 캐시해서 다시 잴 때 토큰 0.
expect=ask 인 질문은 되물었으면 통과, expect=refuse 는 채점에서 뺀다.

실행: python -m pipeline.eval_v2 data/pack.yaml [--answer] [--edge-score] [--model 이름] [--only E1,H3]
출력: 표 (화면) + data/eval/eval_<모델>[_edge][_answer].json
"""
import json
import sys

import yaml

from pipeline import qa_v2
from pipeline.qa_v2 import BUILD, EDGE_SCORE, qa_min, setup

STAGES = ["entry", "reached", "evidence", "answer"]


def hit(gold, got):
    """정답 ID 하나가 얻은 ID 목록에 있나 (* 는 앞부분, class: 는 @mod_key 무시)"""
    for g in got:
        if gold.endswith("*") and g.startswith(gold[:-1]):
            return True
        if gold.startswith("class:") and g.split("@")[0] == gold:
            return True
        if g == gold:
            return True
    return False


def main():
    args = sys.argv[2:]
    qa_v2.NO_ANSWER = "--answer" not in args
    if "--model" in args:
        qa_min.MODEL = args[args.index("--model") + 1]
    only = set(args[args.index("--only") + 1].split(",")) if "--only" in args else None
    gold = yaml.safe_load(open(BUILD.parent / "eval" / "gold.yaml", encoding="utf-8"))
    if only:
        gold = [g for g in gold if g["id"] in only]
    chunks, llm, model, N = setup()
    rows, totals = [], {s: [0, 0] for s in STAGES}
    for g in gold:
        expect = g.get("expect", "answer")
        if expect == "refuse":
            rows.append({"id": g["id"], "skip": "refuse"})
            continue
        try:
            r = qa_v2.ask(g["q"], chunks, llm, model, N)
        except Exception as e:
            rows.append({"id": g["id"], "error": f"{type(e).__name__}: {e}"})
            continue
        row = {"id": g["id"], "asked": "ask" in r, "timing": r.get("timing"), "log": r.get("log")}
        if expect == "ask":
            row["pass"] = "ask" in r
            rows.append(row)
            continue
        st = r.get("stages") or {}
        for s in STAGES:
            if s == "answer" and qa_v2.NO_ANSWER:
                continue
            got = st.get(s, [])
            n = sum(hit(x, got) for x in g["nodes"])
            row[s] = f"{n}/{len(g['nodes'])}"
            totals[s][0] += n
            totals[s][1] += len(g["nodes"])
        rows.append(row)
    # 표
    cols = [s for s in STAGES if not (s == "answer" and qa_v2.NO_ANSWER)]
    print("\n| # | " + " | ".join(cols) + " | 비고 |")
    print("|---|" + "---|" * (len(cols) + 1))
    for r in rows:
        if "skip" in r or "error" in r:
            print(f"| {r['id']} | " + " | ".join("-" for _ in cols) + f" | {r.get('skip') or r['error'][:60]} |")
        elif "pass" in r:
            print(f"| {r['id']} | " + " | ".join("-" for _ in cols) + f" | 되묻기 {'통과' if r['pass'] else '실패'} |")
        else:
            note = "되물음(실패)" if r["asked"] else ""
            print(f"| {r['id']} | " + " | ".join(r.get(c, "0/?") for c in cols) + f" | {note} |")
    print("| 합계 | " + " | ".join(f"{totals[c][0]}/{totals[c][1]}" for c in cols) + " | |")
    tag = f"{qa_min.MODEL}{'_edge' if EDGE_SCORE else ''}{'' if qa_v2.NO_ANSWER else '_answer'}"
    out = BUILD.parent / "eval" / f"eval_{tag}.json"
    out.write_text(json.dumps({"totals": totals, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
