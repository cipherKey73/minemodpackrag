"""그래프 v2 질문 처리 (작동 확인용). qa_min.py 의 흐름을 v2 ID·관계 이름에 맞춘 것.

1. 질문 준비 (question_prep, LLM 1회) -> 이름·모드
2. 입구: 이름 정확 일치(Item·Block name_en, 실패 때만 이름 임베딩) + 색인 청크 벡터 검색 (임베딩 캐시)
3. 따라가기: FOLLOW 관계로 MAX_HOPS 걸음. JeiSlotList(칸 목록)는 걸음 수에 넣지 않고 바로 넘어간다
4. 근거: 도착 노드의 청크(chunks.jsonl) + 코드 노드(Class·Method)의 source 원문 (코드는 임베딩 안 함, 근거로만)
5. 코드 도구: find_definition (클래스 사슬 superclass·interfaces[] 따라, 받은 소스 파일 grep) 최대 3회
6. 답변 LLM 1회

실행: python -m pipeline.qa_v2 data/pack.yaml "질문" ["질문" ...]
      python -m pipeline.qa_v2 data/pack.yaml --file "<검증 질문.txt>"
출력: <pack 폴더>/build_v2/qa_v2_results.json
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml
from dotenv import load_dotenv

PACK_PATH = Path(sys.argv[1])
PACK = yaml.safe_load(open(PACK_PATH, encoding="utf-8"))
load_dotenv(PACK.get("env_file"))

from pipeline import neo4j_http  # noqa: E402
neo4j_http.DB = PACK["neo4j_database"]
from pipeline.neo4j_http import run  # noqa: E402
from pipeline import qa_min  # noqa: E402
from pipeline.question_prep import prepare  # noqa: E402

BUILD = PACK_PATH.parent / "build_v2"
PFX = f"{PACK['pack_id']}@{PACK['pack_version']}|"
SOURCES = Path(PACK["sources_dir"])
EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
K_FIND, THETA_FIND = 10, 0.5          # 설계 부록 초기값
MAX_HOPS = 2
MAX_NODES = 400                        # 한 질문에서 모을 노드 상한 (흔한 재료에서 폭발 방지)
MAX_CHUNKS = 60                        # 답변 LLM 에 넣을 근거 청크 상한
ENTRY_KINDS = {"Item+Block", "Item", "Block", "Mod", "Config", "Quest", "Chapter", "GuideEntry", "PackDataFile",
               "Fluid", "Chemical", "EntityType", "Biome", "Structure", "Enchantment", "MobEffect", "Attribute",
               "Dimension"}
FOLLOW = ["places_block", "input", "output", "catalyst", "render_only", "recipes", "catalysts[].uid",
          "references_config", "block_entity_type", "valid_blocks[]", "instance_class", "class", "superclass",
          "interfaces[]", "TMP_CLASS_METHOD", "loot_table", "codec_json.pools[].entries[].name",
          "codec_json.spawners.<category>[].type", "raw.tasks[].item.id", "raw.rewards[].item.id",
          "raw.dependencies[]", "script"] + [r["path"] for r in yaml.safe_load(
              open(Path(__file__).with_name("graph_schema_v2.yaml"), encoding="utf-8")).get("jar_relations", [])]
SLOT_RELS = ["input", "output", "catalyst", "render_only", "ingredients"]
FORWARD_ONLY = ["class", "instance_class", "superclass", "interfaces[]"]


def short(nid):
    return nid[len(PFX):] if nid.startswith(PFX) else nid


def ns_of(nid):
    local = short(nid)
    kind, _, rest = local.partition(":")
    if kind == "data_file":            # data_file:data/<ns>/<folder>/...
        return rest.split("/")[1]
    return re.split(r"[:/#@]", rest, maxsplit=1)[0]


# ------------------------------------------------------------------ 청크와 벡터
class Chunks:
    def __init__(self):
        self.by_id, self.by_node = {}, {}
        for line in open(BUILD / "chunks.jsonl", encoding="utf-8"):
            c = json.loads(line)
            self.by_id[c["chunk_id"]] = c
            for n in c["node_ids"]:
                self.by_node.setdefault(n, c)   # 가이드처럼 조각이 여럿이면 첫 조각 (나머지는 벡터 입구로 들어옴)
        cache = BUILD / "emb_cache" / "qwen3-embedding-0.6b"
        hashes = json.load(open(cache / "hashes.json", encoding="utf-8"))
        V = np.load(cache / "vectors.npy")
        row = {h: i for i, h in enumerate(hashes)}
        ids = [cid for cid, c in self.by_id.items()
               if c["kind"] in ENTRY_KINDS and c.get("embed", True) and c["hash"] in row]
        self.vec_ids = ids
        self.V = V[[row[self.by_id[c]["hash"]] for c in ids]]
        print(f"청크 {len(self.by_id):,}, 입구 벡터 {len(ids):,}")

    def search(self, model, q, namespaces=None):
        qv = model.encode([q], normalize_embeddings=True, prompt_name="query")[0]
        s = self.V @ qv
        if namespaces:
            s = s.copy()
            for i, cid in enumerate(self.vec_ids):
                if ns_of(cid) not in namespaces:
                    s[i] = -1
        order = np.argsort(-s)[:K_FIND]
        hits = [(self.vec_ids[i], round(float(s[i]), 3)) for i in order]
        nodes = sorted({n for cid, sc in hits if sc >= THETA_FIND for n in self.by_id[cid]["node_ids"]})
        return hits, nodes


def code_chunks(ids):
    """Class(소스 있는 것)·Method 노드의 원문 -> 근거 청크 모양"""
    rows = run("MATCH (n:Node) WHERE n.node_id IN $ids AND n.source IS NOT NULL "
               "RETURN n.node_id AS id, n.source AS src, n.src_file AS f, n.src_start_line AS lo", ids=ids)
    return {r["id"]: {"chunk_id": r["id"], "node_ids": [r["id"]], "kind": "code",
                      "text": f"// {r['f']}:{r['lo']}\n{r['src']}"} for r in rows}


# ------------------------------------------------------------------ 따라가기
def walk(start, namespaces):
    seen, frontier, paths = set(start), list(start), []
    for hop in range(1, MAX_HOPS + 1):
        if not frontier or len(seen) >= MAX_NODES:
            break
        rows = run("MATCH (a:Node)-[r]-(b:Node) WHERE a.node_id IN $ids AND type(r) IN $types "
                   # 클래스 관계는 정방향만 (Class 에서 거꾸로 가면 같은 클래스를 쓰는 아이템 수천 개로 퍼진다)
                   "AND NOT (type(r) IN $fwd_only AND startNode(r) <> a) "
                   # 칸 목록은 들어온 반대쪽으로만: 아이템에서 왔으면 레시피로, 레시피에서 왔으면 재료로
                   # (같은 칸 목록의 다른 아이템·같은 칸을 쓰는 다른 레시피로 새지 않게)
                   "OPTIONAL MATCH (b:JeiSlotList)-[r2]-(c:Node) WHERE type(r2) IN $slot AND c <> a "
                   "AND (type(r) = 'ingredients') <> (type(r2) = 'ingredients') "
                   "RETURN a.node_id AS a, type(r) AS rel, startNode(r) = a AS out, b.node_id AS b, "
                   "b:JeiSlotList AS slot, c.node_id AS c, type(r2) AS rel2 "
                   # 한도가 차기 전에 레시피 입출력이 먼저 들어오게
                   "ORDER BY CASE WHEN b:JeiSlotList THEN 0 ELSE 1 END LIMIT 20000",
                   ids=frontier, types=FOLLOW + ["ingredients"], slot=SLOT_RELS, fwd_only=FORWARD_ONLY)
        nxt = []
        for r in rows:
            tgt, how = (r["c"], f"-{r['rel']}-[slots]-{r['rel2']}-") if r["slot"] else (r["b"], f"-{r['rel']}-")
            if tgt is None or tgt in seen:
                continue
            if len(seen) >= MAX_NODES:
                break
            seen.add(tgt)
            paths.append(f"[{hop}] {short(r['a'])} {how} {short(tgt)}")
            # 모드를 고른 질문이면 그 모드 밖 노드는 도착만 하고 넘어가지 않는다 (클래스·메서드는 이어 간다)
            if not namespaces or ns_of(tgt) in namespaces or short(tgt).startswith(("class:", "method:")):
                nxt.append(tgt)
        frontier = nxt
    return sorted(seen), paths


# ------------------------------------------------------------------ 코드 도구
def class_chain(cid):
    return run("MATCH p = (c:Node {node_id: $id})-[:superclass|`interfaces[]`*0..10]->(x:Class) "
               "WITH x, min(length(p)) AS d RETURN x.node_id AS id, d, x.src_file AS file, "
               "x.src_start_line AS lo, x.src_end_line AS hi ORDER BY d, id", id=cid)


def method_at(file, line):
    rows = run("MATCH (m:Method) WHERE m.src_file = $f AND m.src_start_line <= $l AND m.src_end_line >= $l "
               "RETURN m.node_id AS id ORDER BY m.src_end_line - m.src_start_line LIMIT 1", f=file, l=line)
    return rows[0]["id"] if rows else None


def window(file, line, n=25):
    lines = (SOURCES / file).read_text(encoding="utf-8", errors="replace").split("\n")
    lo = max(0, line - n)
    return f"// {file}:{lo + 1}\n" + "\n".join(lines[lo:line + n])


def find_definition(name, in_class=None):
    if not re.fullmatch(r"[A-Za-z_$][\w$]*", name):
        return {"name": name, "matches": [], "error": "식별자가 아님"}, {}
    pats = qa_min._decl_patterns(name)
    found, scope = [], "none"
    cid = None
    if in_class:
        cid = in_class if in_class.startswith("class:") else None
        if not cid:
            r = run("MATCH (c:Class) WHERE c.name = $n RETURN c.node_id AS id LIMIT 1", n=in_class.removeprefix("class:"))
            cid = r[0]["id"] if r else None
    if cid:
        for c in class_chain(cid):
            if not c["file"]:
                continue
            hits = [(c["file"], ln) for ln, t in enumerate(
                (SOURCES / c["file"]).read_text(encoding="utf-8", errors="replace").split("\n"), 1)
                if c["lo"] <= ln <= c["hi"] and name in t and any(p.search(t) for p in pats)
                and not t.strip().startswith(("//", "*", "return"))]
            if hits:
                found, scope = hits, f"class_chain:{short(c['id'])} (distance {c['d']})"
                break
    if not found and cid:
        # 클래스 사슬에 없으면 그 클래스가 속한 소스 저장소 전체
        r = run("MATCH (c:Node {node_id: $id}) RETURN c.src_file AS f", id=cid)
        if r and r[0]["f"]:
            root = SOURCES / "/".join(r[0]["f"].split("/")[:2])
            for p in root.rglob("*.java"):
                rel = str(p.relative_to(SOURCES)).replace("\\", "/")
                for ln, t in enumerate(p.read_text(encoding="utf-8", errors="replace").split("\n"), 1):
                    # 이름이 든 줄만 정규식 검사 (긴 줄에서 선언 정규식이 오래 걸려 질문 하나가 20분 멈춘 적 있음)
                    if name in t and len(t) < 400 and any(pt.search(t) for pt in pats)                             and not t.strip().startswith(("//", "*", "return")):
                        found.append((rel, ln))
            scope = f"repo:{root.name}"
    added = {}
    for f, ln in found[:5]:
        mid = method_at(f, ln)
        if mid:
            added.update(code_chunks([mid]))
        else:
            added[f"code:{f}:{ln}"] = {"chunk_id": f"code:{f}:{ln}", "node_ids": [], "kind": "code",
                                       "text": window(f, ln)}
    return {"name": name, "in_class": in_class, "scope": scope, "total": len(found),
            "matches": [{"file": f, "line": ln} for f, ln in found[:5]]}, added


def explore_code(llm, question, collected, log):
    code = {k: v for k, v in collected.items() if v.get("kind") == "code"}
    if not code:
        log.append("code: 코드 근거 없음, 도구 호출 안 함")
        return
    msgs = [{"role": "system", "content":
             "You are looking at Java source chunks from Minecraft mods. If answering the question needs a "
             "definition that is referenced but not shown (a superclass, a constant, a method), call "
             "find_definition with that exact name and the class id (the chunk id starting with 'class:') where "
             "it is used. Call tools only when needed. Reply 'done' when nothing else is needed."},
            {"role": "user", "content": f"Question: {question}\n\nCode chunks:\n{qa_min.fmt(code)}"}]
    tool = json.loads(json.dumps(qa_min.TOOL))
    for _ in range(qa_min.MAX_TOOL_CALLS):
        resp = llm.chat.completions.create(model=qa_min.MODEL, messages=msgs, tools=[tool])
        m = resp.choices[0].message
        if not m.tool_calls:
            log.append(f"code: LLM 종료 ({(m.content or '').strip()[:80]})")
            return
        msgs.append(m.model_dump(exclude_none=True))
        tc = m.tool_calls[0]
        args = json.loads(tc.function.arguments)
        res, added = find_definition(args.get("name", ""), args.get("in_class"))
        log.append(f"tool: find_definition({args}) scope={res.get('scope')} total={res.get('total')} -> {list(added)}")
        collected.update({k: v for k, v in added.items() if k not in collected})
        msgs.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(
            {**res, "chunks": {k: v["text"] for k, v in added.items()}}, ensure_ascii=False)[:20000]})
        for extra in m.tool_calls[1:]:
            msgs.append({"role": "tool", "tool_call_id": extra.id, "content": "skipped: one call per turn"})
    log.append(f"code: 최대 {qa_min.MAX_TOOL_CALLS}회 도달")


# ------------------------------------------------------------------ 답변
def source_status(collected):
    """근거에 나온 모드마다 소스 상태 (라이선스 표 + 받은 소스). 표의 값을 옮길 뿐 지어내지 않는다"""
    import csv
    lic = {r["modId"]: r for r in csv.DictReader(open(Path(PACK["extracted_dir"]).parent.parent / "docs" /
                                                      "mod_sources.csv", encoding="utf-8-sig"))}
    fetched = {p.parent.parent.name for p in SOURCES.glob("*/*/.fetched.json")}
    out = {}
    for c in collected.values():
        for n in c["node_ids"]:
            ns = ns_of(n)
            if ns in out or short(n).startswith(("class:", "method:")):
                continue
            row = lic.get(ns)
            if ns in fetched:
                out[ns] = "source code available"
            elif row is None or ns == "minecraft":
                out[ns] = "no mod source code (vanilla or not a code mod)"
            elif row["판정"] not in {"사용 가능", "사용 가능(조건)", "개인용만"}:
                out[ns] = f"source code not usable for license reasons ({row['판정']})"
            else:
                out[ns] = "source code usable but not collected yet"
    return out


def main():
    from pipeline.name_resolve import Names
    from pipeline.step4_embed import load_model
    args = sys.argv[2:]
    if args and args[0] == "--file":
        qs = [l.strip() for l in open(args[1], encoding="utf-8") if l.strip() and not l.startswith(("[", "검증"))]
    else:
        qs = args
    chunks, llm = Chunks(), qa_min.client()
    model = load_model(EMBED_MODEL)
    N = Names(model=model)
    # v2 의 Mod 노드 ID 는 팩 접두어가 붙어 있다 -> 모드 사전 키를 접두어 없는 모드 ID 로
    for k in list(N.mods):
        if k.startswith(PFX):
            v = N.mods.pop(k)
            short_k = k[len(PFX) + len("mod:"):]
            N.mods.setdefault(short_k, []).extend(v)
            N.mod_display.setdefault(short_k, N.mod_display.pop(k, short_k))
    qa_min.code_availability = source_status
    results = []
    for q in qs:
        try:
            results.append(ask(q, chunks, llm, model, N))
        except Exception as e:   # 한 질문 실패가 나머지를 막지 않게
            results.append({"question": q, "error": f"{type(e).__name__}: {e}"})
            print("ERROR", q, e, flush=True)
    out = BUILD / "qa_v2_results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", out)


def ask(q, chunks, llm, model, N):
    if True:
        log = []
        prep, _ = prepare(llm, qa_min.MODEL, q)
        log.append(f"prep: {json.dumps(prep, ensure_ascii=False)}")
        name_start, nss, asks = qa_min.resolve(prep, N, None, log)
        nss = {short(m).removeprefix("mod:") for m in nss}
        if asks:
            r = {"question": q, "ask": qa_min.ask_message(q, asks, N), "log": log}
            print(json.dumps(r, ensure_ascii=False, indent=1), flush=True)
            return r
        qe = prep["question_en"]
        hits, vec_start = chunks.search(model, qe, nss or None)
        log.append(f"entry(name): {[short(n) for n in name_start]}")
        log.append(f"entry(vector): {[(short(c), s) for c, s in hits]}")
        start = list(dict.fromkeys(name_start + vec_start))
        reached, paths = walk(start, nss)
        collected = {}
        for n in reached:
            c = chunks.by_node.get(n)
            if c:
                collected[c["chunk_id"]] = c
        collected.update(code_chunks([n for n in reached if short(n).startswith(("class:", "method:"))]))
        # 시작 노드 청크를 앞에 두고, 상한을 넘으면 뒤를 자른다
        first = [chunks.by_node[n]["chunk_id"] for n in start if n in chunks.by_node]
        order = list(dict.fromkeys(first + list(collected)))[:MAX_CHUNKS]
        collected = {k: collected[k] for k in order if k in collected}
        log.append(f"walk: 노드 {len(reached)}개, 근거 {len(collected)}개")
        explore_code(llm, qe, collected, log)
        ans, usage = qa_min.answer(llm, qe, collected)
        r = {"question": q, "question_en": qe, "answer": ans.get("answer"),
             "evidence_ids": [short(i) for i in ans.get("evidence_ids", [])],
             "common_knowledge_used": ans.get("common_knowledge_used", []),
             "start_nodes": [short(n) for n in start], "paths": paths[:200], "log": log}
        print(json.dumps({k: r[k] for k in ("question", "answer", "evidence_ids")}, ensure_ascii=False, indent=1),
              flush=True)
        return r


if __name__ == "__main__":
    main()
