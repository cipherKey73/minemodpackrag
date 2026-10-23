"""단계별 자동 채점 (2026-10-23 사용자 승인). 정답 근거표 data/eval/gold.yaml 기준.

질문마다 정답 근거 노드가
  1. 입구 : 시작 노드(이름 + 벡터)에 잡혔나
  2. 도착 : 따라가기로 도착했나
  3. 근거 : 답변 LLM 에 보낼 근거 청크에 들어갔나
  4. 답   : 답변이 근거로 인용했나 (--answer 일 때만, 답변 LLM 토큰 사용)
1~3 은 답변 LLM 없이 잰다. 질문 준비 결과는 data/eval/prep_cache.json 에 캐시해서 다시 잴 때 토큰 0.
expect=ask 인 질문은 되물었으면 통과, expect=refuse 는 채점에서 뺀다.

실행: python -m pipeline.eval_v2 data/pack.yaml [--answer] [--modes off,topk:5,topp:0.8] [--model 이름] [--only E1,H3]
  --modes: 관계 고르는 방식 여러 개를 한 번 띄운 프로세스에서 차례로 (모델·벡터를 다시 안 불러서 빠름)
출력: 표 (화면) + data/eval/eval_<모델>_<방식>[_answer].json (질문마다 로그, 정답 노드별 단계 표시)
"""
import json
import re
import sys
import time

import yaml

from pipeline import qa_v2
from pipeline.qa_v2 import BUILD, qa_min, setup

STAGES = ["entry", "reached", "evidence", "answer"]
PROGRESS = BUILD.parent / "eval" / "progress.txt"   # 채점 진행 (문항마다 한 줄, 실행할 때마다 새로)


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
    t0 = time.time()
    PROGRESS.write_text("", encoding="utf-8")
    chunks, llm, model, N = setup()
    progress(f"준비 {time.time() - t0:.1f}초")
    modes = (args[args.index("--modes") + 1].split(",") if "--modes" in args
             else [qa_v2.EDGE_PICK if qa_v2.EDGE_SCORE else "off"])
    for mode in modes:
        qa_v2.EDGE_SCORE = mode != "off"
        if mode != "off":
            qa_v2.EDGE_PICK = mode
        t1 = time.time()
        score(gold, chunks, llm, model, N, mode)
        progress(f"[{mode}] 끝 {time.time() - t1:.1f}초")


PATH_RE = re.compile(r"^\[(\d+)\] (\S+) (\S+) (\S+)$")


def noise(paths, gold_nodes):
    """담은 노드를 관계별·출발 노드별로 세고, 그중 정답 노드 수 (잡음 비율 확인용)"""
    by_rel, by_from = {}, {}
    for p in paths:
        m = PATH_RE.match(p)
        if not m:
            continue
        _, a, how, t = m.groups()
        g = int(any(hit(x, [t]) for x in gold_nodes))
        for d, k in ((by_rel, how), (by_from, a)):
            d.setdefault(k, [0, 0])
            d[k][0] += 1
            d[k][1] += g
    top = lambda d: dict(sorted(d.items(), key=lambda x: -x[1][0])[:15])
    return {"nodes": sum(v[0] for v in by_rel.values()), "gold": sum(v[1] for v in by_rel.values()),
            "by_rel [노드, 정답]": top(by_rel), "by_from [노드, 정답]": top(by_from)}


def progress(line):
    print(line, flush=True)
    with open(PROGRESS, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def score(gold, chunks, llm, model, N, mode):
    rows, totals = [], {s: [0, 0] for s in STAGES}
    for i, g in enumerate(gold, 1):
        expect = g.get("expect", "answer")
        if expect == "refuse":
            rows.append({"id": g["id"], "skip": "refuse"})
            continue
        try:
            r = qa_v2.ask(g["q"], chunks, llm, model, N, g.get("mod"))
        except Exception as e:
            rows.append({"id": g["id"], "error": f"{type(e).__name__}: {e}"})
            continue
        row = {"id": g["id"], "q": g["q"], "asked": "ask" in r, "timing": r.get("timing"), "log": r.get("log")}
        if not qa_v2.NO_ANSWER:   # 답변을 눈으로 확인할 수 있게 원문 저장
            row["answer_text"] = r.get("answer") or r.get("ask")
            row["cited"] = r.get("evidence_ids")
        if r.get("paths") is not None:
            row["noise"] = noise(r["paths"], g["nodes"])
        pm = (r.get("stages") or {}).get("path_meta")
        if pm:   # 진단: 근거 노드별 걸음·다리 크기·입구 점수, 정답 여부
            row["path_meta"] = {n: {**m, "gold": any(hit(x, [n]) for x in g["nodes"])} for n, m in pm.items()}
        ev = (r.get("stages") or {}).get("evidence_chunks")
        if ev is not None:   # 근거 정밀도: 정답 노드를 담은 청크 수, 첫 정답 청크 순위, 토큰
            golds = [i for i, c in enumerate(ev, 1) if any(hit(x, c["nodes"]) for x in g["nodes"])]
            # 정답 노드가 내용째 남았나 (합친 목록 청크에 이름만 있으면 이름만)
            full = [x for x in g["nodes"] if any(hit(x, c["nodes"]) for c in ev if not c.get("merged"))]
            name_only = [x for x in g["nodes"] if x not in full and any(hit(x, c["nodes"]) for c in ev)]
            row["precision"] = {"chunks": len(ev), "gold_chunks": len(golds),
                                "first_gold_rank": golds[0] if golds else None,
                                "tokens": sum(c["tokens"] for c in ev),
                                "gold_tokens": sum(ev[i - 1]["tokens"] for i in golds),
                                "gold_full": len(full), "gold_name_only": len(name_only)}
            row["evidence_chunks [id, 토큰, 정답]"] = [[c["id"], c["tokens"], i in golds] for i, c in enumerate(ev, 1)]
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
            for x in g["nodes"]:   # 정답 노드마다 어느 단계까지 잡혔나 (눈으로 확인용)
                row.setdefault("gold", {}).setdefault(x, [])
                if hit(x, got):
                    row["gold"][x].append(s)
            row[s] = f"{n}/{len(g['nodes'])}"
            totals[s][0] += n
            totals[s][1] += len(g["nodes"])
        rows.append(row)
        walks = " ".join(l.split(": ", 1)[1].split(", ")[-1] for l in (r.get("log") or []) if l.startswith("walk["))
        nz, pr = row.get("noise") or {}, row.get("precision") or {}
        progress(f"[{mode}] {i}/{len(gold)} {g['id']} {(r.get('timing') or {}).get('total_s')}초 "
                 f"(따라가기 DB {walks or '-'}) 입구 {row.get('entry')} 도착 {row.get('reached')} "
                 f"근거 {row.get('evidence')} | 담은 노드 {nz.get('nodes', '-')} 중 정답 {nz.get('gold', '-')} | "
                 f"근거 청크 {pr.get('chunks', '-')}개 중 정답 {pr.get('gold_chunks', '-')}, "
                 f"첫 정답 {pr.get('first_gold_rank', '-')}번째, {pr.get('tokens', '-')} 토큰")
    # 표
    cols = [s for s in STAGES if not (s == "answer" and qa_v2.NO_ANSWER)]
    print(f"\n[{mode}]\n| # | " + " | ".join(cols) + " | 근거 청크 | 정답 청크 | 첫 정답 | 토큰 | 비고 |")
    print("|---|" + "---|" * (len(cols) + 5))
    for r in rows:
        if "skip" in r or "error" in r:
            print(f"| {r['id']} | " + " | ".join("-" for _ in cols) + f" | {r.get('skip') or r['error'][:60]} |")
        elif "pass" in r:
            print(f"| {r['id']} | " + " | ".join("-" for _ in cols) + f" | 되묻기 {'통과' if r['pass'] else '실패'} |")
        else:
            note = "되물음(실패)" if r["asked"] else ""
            pr = r.get("precision") or {}
            print(f"| {r['id']} | " + " | ".join(r.get(c, "0/?") for c in cols) +
                  f" | {pr.get('chunks', '-')} | {pr.get('gold_chunks', '-')} | {pr.get('first_gold_rank') or '-'} "
                  f"| {pr.get('tokens', '-')} | {note} |")
    prs = [r["precision"] for r in rows if r.get("precision")]
    ch, gc, tk = (sum(p[k] for p in prs) for k in ("chunks", "gold_chunks", "tokens"))
    gf, gn = (sum(p.get(k, 0) for p in prs) for k in ("gold_full", "gold_name_only"))
    print(f"정답 노드: 내용째 {gf}, 이름만 {gn}")
    print("| 합계 | " + " | ".join(f"{totals[c][0]}/{totals[c][1]}" for c in cols) +
          f" | {ch} | {gc} ({gc / max(ch, 1):.0%}) | | {tk} (평균 {tk // max(len(prs), 1)}) | |")
    totals["precision"] = {"chunks": ch, "gold_chunks": gc, "tokens": tk}
    tag = f"{qa_min.MODEL}_{mode.replace(':', '')}{'' if qa_v2.NO_ANSWER else '_answer'}"
    out = BUILD.parent / "eval" / f"eval_{tag}.json"
    out.write_text(json.dumps({"totals": totals, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
