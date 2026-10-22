"""최소 버전 질문 처리 (설계 6단계의 일부만). 이름 입구는 name_resolve (2026-10-22).

1. 입구: 이름 사전(lang_en_us 값 그대로)에서 질문 속 구절과 정확히 일치하는 이름 -> 그 키를 쓰는 노드
   (대소문자만 무시. 범위는 Mekanism 4종 네임스페이스)
2. 따라가기: 정해진 관계 6종을 방향 구분 없이 2걸음까지 전부
3. 근거: 도착한 노드의 청크 (data/build/chunks.jsonl)
4. 코드: LLM 이 클래스 원문을 보고 find_definition(이름)을 최대 3회 호출. 소스 폴더 grep 으로 정의 위치를 찾고
   그 위치를 담은 청크를 돌려준다
5. 답변: 모은 청크로 LLM 1회 -> {"answer", "evidence_ids"}

하지 않음: 번역, 벡터 검색, 관계 의미 점수, 목록형, 심볼 색인

실행: python -m pipeline.qa_min      -> data/build/qa_min_results.json
"""
import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

from pipeline.common import BUILD, ROOT, SOURCES, dump_file
from pipeline.neo4j_http import run
from pipeline.question_prep import prepare

load_dotenv(ROOT / ".env")
GMS_BASE_URL = "https://api.openai.com/v1/"
MODEL = os.environ.get("GMS_MODEL", "gpt-5.4-mini")

NAMESPACES = ["mekanism", "mekanismgenerators", "mekanismadditions", "mekanismtools"]
FOLLOW = ["produces", "consumes", "places_block", "references_config",
          "creates_block_entity", "creates_instance_of"]
MAX_HOPS = 2
MAX_TOOL_CALLS = 3
MAX_MATCHES = None   # find_definition 이 돌려줄 위치 수 (None = 전부). 첫 실행은 5

QUESTIONS = [
    {"q": "How do I make a crusher?", "expect_ids": ["recipe:mekanism:crusher"],
     "expect": "작업대 조합 RCR/BXB/RCR (Redstone, Basic Circuit, Lava Bucket, Steel Casing)"},
    {"q": "How much power does the crusher use?",
     "expect_ids": ["config:mekanism/Mekanism/machine-usage.toml#crusher"], "expect": "작업당 50 J"},
    {"q": "How long does the crusher take to process one item?",
     "expect_ids": ["class:mekanism.common.tile.prefab.TileEntityElectricMachine"], "expect": "200틱(10초)"},
]

# 사용자가 준 테스트 질문 5개 (2026-10-22). 정답은 사용자가 쓴 그대로. 근거 ID 는 사용자가 이름을 준 것만 적음
QUESTIONS_V2 = [
    {"q": "Which machines can perform crushing recipes?",
     "expect": "Crusher + Crushing Factory 4종 (has_workstation 5개)",
     "expect_ids": ["item:mekanism:crusher", "item:mekanism:basic_crushing_factory",
                    "item:mekanism:advanced_crushing_factory", "item:mekanism:elite_crushing_factory",
                    "item:mekanism:ultimate_crushing_factory"]},
    {"q": "What is a Steel Casing used for?",
     "expect": "Mekanism 레시피 28개 (Generators의 Gas-Burning Generator 포함)", "expect_ids": []},
    {"q": "Which items reduce fall damage?",
     "expect": "Free Runners (Armored 포함), MekaSuit Boots. 근거는 gear.toml의 fall 설정", "expect_ids": []},
    {"q": "What can I make from osmium ore?",
     "expect": "농축 → Osmium Dust ×2 등 Mekanism 가공 레시피 (덤프 v3 이후 확인 대상, 지금은 실패가 정상)",
     "expect_ids": []},
    {"q": "How long does the crusher take with 4 speed upgrades?",
     "expect": "약 63틱 (200 × 10^(-4/8)). maxUpgradeMultiplier = 10은 덤프, 공식은 소스", "expect_ids": []},
]

# 설계 부록 retrieval_config.yaml 초기값
K_FIND, THETA_FIND = 10, 0.5
EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
VECTORS = BUILD / "vectors_qwen3-embedding-0.6b_all"
INDEX_PREFIXES = ("item:", "block:", "mod:")   # 색인층 청크 (지금 데이터가 있는 색인층 노드)
# 설정 청크도 벡터 입구 후보 (2026-10-22). 설정 주석·툴팁은 모드 개발자가 쓴 원문이고,
# 그 안에 적힌 아이템 이름을 이름 사전으로 정확 일치시켜 아이템 노드로 넘어간다 (name_in_text)
VECTOR_PREFIXES = INDEX_PREFIXES + ("config:",)


# ------------------------------------------------------------------ 1. 이름 입구
# 질문 준비의 names·mods -> pipeline/name_resolve.py (정확 일치, 실패 때만 임베딩, 2개 이상 모드면 되묻기)


class VectorEntry:
    """설계 6단계 2번: 질문 벡터로 색인층 벡터 검색 상위 K_FIND 개, 유사도 THETA_FIND 이상.
    데이터 범위(Mekanism) 안의 색인층 청크만 본다."""

    def __init__(self):
        import numpy as np
        from pipeline.step4_embed import load_model
        self.np = np
        meta = json.load(open(str(VECTORS) + ".ids.json", encoding="utf-8"))
        V = np.load(str(VECTORS) + ".npy")
        keep = [i for i, cid in enumerate(meta["chunk_ids"])
                if cid.startswith(VECTOR_PREFIXES) and in_scope(cid)]
        self.V, self.ids = V[keep], [meta["chunk_ids"][i] for i in keep]
        self.model = load_model(EMBED_MODEL)

    def search(self, question_en, chunks, namespaces=None):
        qv = self.model.encode([question_en], normalize_embeddings=True, prompt_name="query")[0]
        s = self.V @ qv
        if namespaces:
            s = s.copy()
            for i, cid in enumerate(self.ids):
                if node_namespace(cid) not in namespaces:
                    s[i] = -1
        order = self.np.argsort(-s)[:K_FIND]
        hits = [(self.ids[i], round(float(s[i]), 3)) for i in order]
        # 청크 하나를 Item·Block 이 공유하면 두 노드 모두 시작 노드
        nodes = sorted({n for cid, sc in hits if sc >= THETA_FIND for n in chunks.by_id[cid]["node_ids"]})
        return hits, nodes


def node_namespace(node_id):
    kind, _, rest = node_id.partition(":")
    return re.split(r"[:/]", rest, maxsplit=1)[0]


def name_in_text(text, N, ns):
    """청크 텍스트 안에 그대로 적힌 아이템·블록 이름 (대소문자만 무시, 단어 경계) -> 그 이름의 노드.
    이름 사전은 name_resolve.Names (모든 Item·Block 의 name_en). 후보는 설정 청크와 같은 모드(ns)의 노드만.
    긴 이름이 짧은 이름을 포함하면 긴 것만."""
    low = text.lower()
    found = [n for n, ids in N.items.items()
             if any(node_namespace(i) == ns for i in ids)
             and re.search(rf"(?<![a-z0-9]){re.escape(n)}(?![a-z0-9])", low)]
    found = [n for n in found if not any(n != m and n in m for m in found)]
    nodes = sorted({i for n in found for i in N.items[n] if node_namespace(i) == ns})
    return sorted(found), nodes


# ------------------------------------------------------------------ 2. 따라가기
def in_scope(node_id):
    """데이터 범위(Mekanism 4종)에 드는 노드인지. node_id 의 네임스페이스로만 판단한다."""
    kind, _, rest = node_id.partition(":")
    if kind in ("class", "method"):
        return rest.startswith("mekanism.")
    ns = re.split(r"[:/]", rest, maxsplit=1)[0]
    return ns in NAMESPACES


def walk(start):
    """범위 밖 노드(예: 모든 블록을 받는 integrateddynamics:special/facade 레시피)는 도착만 하고 넘어가지 않는다."""
    seen, frontier, paths = set(start), list(start), []
    for hop in range(1, MAX_HOPS + 1):
        rows = run("MATCH (a:Node)-[r]-(b:Node) WHERE a.node_id IN $ids AND type(r) IN $types "
                   "RETURN a.node_id AS a, type(r) AS rel, startNode(r) = a AS out, b.node_id AS b "
                   "ORDER BY a, rel, b", ids=frontier, types=FOLLOW)
        nxt = []
        for r in rows:
            arrow = f"-{r['rel']}->" if r["out"] else f"<-{r['rel']}-"
            paths.append(f"[{hop}] {r['a']} {arrow} {r['b']}")
            if r["b"] not in seen:
                seen.add(r["b"])
                if in_scope(r["b"]):
                    nxt.append(r["b"])
        frontier = nxt
    return sorted(seen), paths


# ------------------------------------------------------------------ 3. 청크
class Chunks:
    def __init__(self):
        self.by_node, self.by_file, self.by_id = {}, {}, {}
        for line in open(BUILD / "chunks.jsonl", encoding="utf-8"):
            c = json.loads(line)
            self.by_id[c["chunk_id"]] = c
            for nid in c["node_ids"]:
                self.by_node[nid] = c
            src = c["source"]
            if isinstance(src, dict) and "file" in src:
                self.by_file.setdefault(src["file"], []).append(c)

    def for_nodes(self, ids):
        out = {}
        for i in ids:
            c = self.by_node.get(i)
            if c:
                out[c["chunk_id"]] = c
        return out

    def at(self, file, line):
        """그 줄을 담은 청크 중 가장 짧은 것"""
        cands = [c for c in self.by_file.get(file, [])
                 if c["source"]["start_line"] <= line <= c["source"]["end_line"]]
        return min(cands, key=lambda c: c["source"]["end_line"] - c["source"]["start_line"], default=None)


# ------------------------------------------------------------------ 4. find_definition
def _decl_patterns(name):
    return [re.compile(rf"\b(class|interface|enum|record)\s+{re.escape(name)}\b"),
            re.compile(rf"^\s*(public|protected|private|static|final|abstract|\s)*[\w<>\[\],.? ]+\s+{re.escape(name)}\s*(=|;|\()")]


def _grep(path, pats, lo=1, hi=None):
    """파일의 lo~hi 줄에서 선언 줄을 찾는다."""
    rel = str(path.relative_to(ROOT)).replace("\\", "/")
    out = []
    for ln, text in enumerate(path.read_text(encoding="utf-8", errors="replace").split("\n"), 1):
        if ln < lo or (hi and ln > hi):
            continue
        if any(pt.search(text) for pt in pats) and not text.strip().startswith(("//", "*", "return")):
            out.append((rel, ln))
    return out


def class_chain(class_name):
    """자기 클래스 -> 덤프 extends/implements 를 따라간 상위 클래스들 (가까운 순, 같은 거리는 node_id 순).
    Java 가 이름을 찾는 순서와 같다."""
    cid = class_name if class_name.startswith("class:") else f"class:{class_name}"
    return run("MATCH p = (c:Node {node_id: $id})-[:extends|implements*0..10]->(x:Class) "
               "WITH x, min(length(p)) AS d RETURN x.node_id AS id, d, x.src_file AS file, "
               "x.src_start_line AS lo, x.src_end_line AS hi ORDER BY d, id", id=cid)


def find_definition(name, chunks, in_class=None):
    """이름의 선언 위치를 찾는다.
    in_class 가 있으면: 그 클래스와 상위 클래스(덤프 extends/implements) 안에서 가까운 것부터 찾고,
    찾으면 거기서 멈춘다. 없거나 in_class 가 없으면: Mekanism 4종 소스 전체 grep."""
    if not re.fullmatch(r"[A-Za-z_$][\w$]*", name):
        return {"name": name, "matches": [], "error": "식별자가 아님"}
    pats = _decl_patterns(name)
    found, scope = [], "all_sources"
    if in_class:
        chain = class_chain(in_class)
        for c in chain:
            if not c["file"]:
                continue  # 소스 없는 클래스 (라이브러리 등)
            hits = _grep(ROOT / c["file"], pats, c["lo"], c["hi"])
            if hits:
                found, scope = hits, f"class_chain:{c['id']} (distance {c['d']})"
                break
        if not found:
            scope = f"class_chain_miss({len(chain)} classes) -> all_sources"
    if not found:
        for mod in NAMESPACES:
            for p in (SOURCES / mod).rglob("*.java"):
                found += _grep(p, pats)
    matches = []
    for rel, ln in found:
        c = chunks.at(rel, ln)
        matches.append({"file": rel, "line": ln, "chunk_id": c["chunk_id"] if c else None})
    return {"name": name, "in_class": in_class, "scope": scope,
            "matches": matches[:MAX_MATCHES], "total": len(matches)}


# ------------------------------------------------------------------ LLM
def client():
    # GMS 가 429(잠시 후 다시)를 자주 돌려주므로 SDK 재시도를 늘린다
    return OpenAI(api_key=os.environ["GMS_KEY"], base_url=GMS_BASE_URL, timeout=120, max_retries=6)


def fmt(chunks):
    return "\n\n".join(f"### {cid}\n{c['text']}" for cid, c in chunks.items())


TOOL = {"type": "function", "function": {
    "name": "find_definition",
    "description": "Find where a Java class, field, or method name is declared in the mod source code. "
                   "If you give in_class (the fully qualified class where the name is used, e.g. the chunk id "
                   "without 'class:'), it searches that class and its superclasses first, like Java does. "
                   "Returns file, line and the chunk id; the chunk text is added to the evidence.",
    "parameters": {"type": "object", "properties": {
        "name": {"type": "string"},
        "in_class": {"type": "string", "description": "fully qualified class name where the name is used"}},
        "required": ["name"]}}}


TOOL_USAGES = {"type": "function", "function": {
    "name": "find_usages",
    "description": "Find where a Java class name is used in the mod source code (not where it is declared), "
                   "e.g. the methods that handle an event class. Returns file, line and the chunk id; "
                   "the chunk text is added to the evidence.",
    "parameters": {"type": "object", "properties": {
        "name": {"type": "string", "description": "class name, simple or fully qualified (e.g. an Event node id "
                                                  "without 'event:')"}},
        "required": ["name"]}}}


def find_usages(name, chunks):
    """이름을 쓰는 곳 (선언·import 줄 제외). Event 노드에서 코드로 갈 때 쓴다.
    전체 이름(net.neoforged...PlayerEvent$Clone)이면 마지막 단순 이름(Clone 이 아니라 PlayerEvent.Clone)으로 찾는다."""
    simple = name.removeprefix("event:").rsplit(".", 1)[-1].replace("$", ".")
    if not re.fullmatch(r"[A-Za-z_$][\w$.]*", simple):
        return {"name": name, "matches": [], "error": "식별자가 아님"}
    use = re.compile(rf"(?<![\w.]){re.escape(simple)}\b")
    decl = _decl_patterns(simple.rsplit(".", 1)[-1])
    found = []
    for mod in NAMESPACES:
        for p in (SOURCES / mod).rglob("*.java"):
            rel = str(p.relative_to(ROOT)).replace("\\", "/")
            for ln, text in enumerate(p.read_text(encoding="utf-8", errors="replace").split("\n"), 1):
                t = text.strip()
                if t.startswith(("import ", "//", "*", "package ")) or not use.search(text):
                    continue
                if any(pt.search(text) for pt in decl[:1]):   # 타입 선언 줄은 사용이 아님
                    continue
                found.append((rel, ln))
    matches = []
    for rel, ln in found:
        c = chunks.at(rel, ln)
        matches.append({"file": rel, "line": ln, "chunk_id": c["chunk_id"] if c else None})
    return {"name": name, "searched": simple, "matches": matches[:MAX_MATCHES], "total": len(matches)}


def explore_code(llm, question, collected, chunks, log, events=()):
    """LLM 이 코드 청크(또는 시작 노드의 Event)를 보고 더 찾아볼 이름을 고른다 (최대 3회)."""
    code = {k: v for k, v in collected.items() if k.startswith(("class:", "method:"))}
    if not code and not events:
        log.append("code: 수집된 코드 청크·Event 없음, 도구 호출 안 함")
        return
    ev = f"\n\nEvent nodes reached: {', '.join(events)}" if events else ""
    msgs = [{"role": "system", "content":
             "You are looking at Java source chunks from a Minecraft mod. If answering the question needs a "
             "definition that is referenced but not shown (a superclass, a constant, a method), call "
             "find_definition with that exact name. To see the code that handles an event class, call "
             "find_usages with the event class name. Call tools only when needed. "
             "Reply 'done' when nothing else is needed."},
            {"role": "user", "content": f"Question: {question}{ev}\n\nCode chunks:\n{fmt(code) or '(none)'}"}]
    for _ in range(MAX_TOOL_CALLS):
        resp = llm.chat.completions.create(model=MODEL, messages=msgs, tools=[TOOL, TOOL_USAGES])
        m = resp.choices[0].message
        if not m.tool_calls:
            log.append(f"code: LLM 종료 ({(m.content or '').strip()[:80]})")
            return
        msgs.append(m.model_dump(exclude_none=True))
        for tc in m.tool_calls[:1]:
            args = json.loads(tc.function.arguments)
            if tc.function.name == "find_usages":
                name = args.get("name", "")
                res = find_usages(name, chunks)
                log.append(f"tool: find_usages({name}) total={res.get('total')} -> "
                           f"{[(x['file'].rsplit('/', 1)[-1], x['line'], x['chunk_id']) for x in res['matches']]}")
            else:
                name, in_class = args.get("name", ""), args.get("in_class")
                res = find_definition(name, chunks, in_class)
                log.append(f"tool: find_definition({name}, in_class={in_class}) scope={res.get('scope')} total={res.get('total')} -> "
                           f"{[(x['file'].rsplit('/', 1)[-1], x['line'], x['chunk_id']) for x in res['matches']]}")
            added = {}
            for x in res["matches"]:
                c = chunks.by_node.get(x["chunk_id"]) if x["chunk_id"] else None
                if c and c["chunk_id"] not in collected:
                    collected[c["chunk_id"]] = c
                    added[c["chunk_id"]] = c
            msgs.append({"role": "tool", "tool_call_id": tc.id,
                         "content": json.dumps({**res, "chunks": {k: v["text"] for k, v in added.items()}},
                                               ensure_ascii=False)[:20000]})
            for extra in m.tool_calls[1:]:   # 한 번에 하나씩만 처리
                msgs.append({"role": "tool", "tool_call_id": extra.id, "content": "skipped: one call per turn"})
    log.append(f"code: 최대 {MAX_TOOL_CALLS}회 도달")


def code_availability(collected):
    """근거에 나온 모드마다 소스 코드를 쓸 수 있는지 (mod_sources.csv 판정 + 받은 소스). 값을 지어내지 않고 표에서 옮긴다."""
    from pipeline.common import CODE_OK_VERDICTS, FETCH_REPORT_JSON, read_json, read_mod_sources
    rows = read_mod_sources()
    fetched = {m["modId"] for m in read_json(FETCH_REPORT_JSON)["mods"] if m["status"] == "ok"}
    mods = set()
    for cid, c in collected.items():
        for nid in c["node_ids"]:
            kind, _, rest = nid.partition(":")
            if kind not in ("class", "method", "script"):
                mods.add(re.split(r"[:/]", rest, maxsplit=1)[0])
    out = {}
    for ns in sorted(mods):
        row = rows.get(ns)
        if ns in fetched:
            out[ns] = "source code available"
        elif row is None or ns == "minecraft":
            out[ns] = "no mod source code (vanilla or not a code mod)"
        elif row["판정"] not in CODE_OK_VERDICTS or not row["소스 링크"]:
            out[ns] = f"source code not usable for license reasons ({row['판정']})"
        else:
            out[ns] = "source code usable but not collected yet"
    return out


def answer(llm, question, collected):
    avail = code_availability(collected)
    msgs = [{"role": "system", "content":
             "Answer the Minecraft modpack question using the evidence chunks. Each chunk starts with "
             "'### <id>'. Numbers from dump data (recipes, configs) take priority over source code. "
             "Treat this database (game dump data) as the whole game: dump data is normally complete, so if the "
             "evidence shows no recipe, relation or setting for something, state plainly that it does not exist; "
             "do not hedge. The exception is values that exist only in source code (e.g. processing time): if the "
             "needed code is missing, say why using this per-mod source status - for 'not usable for license "
             "reasons' say it cannot be verified because of the license; for 'not collected yet' say the source "
             f"has not been collected yet. Per-mod source status: {json.dumps(avail)}. "
             "You may use basic vanilla Minecraft common knowledge (for example 20 ticks = 1 second) only "
             "when the evidence does not contain it, and you must say so: write each such fact in "
             "common_knowledge_used and mark it in the answer as (common knowledge). Behavior, formulas and numbers of mods "
             "(for example how upgrades change processing time) are never common knowledge: if the evidence does not "
             "show them, say they could not be confirmed from the evidence and do not give a number. "
             "Copy evidence ids exactly as written after '### '. "
             "Return JSON: {\"answer\": string, \"evidence_ids\": [chunk ids you used], "
             "\"common_knowledge_used\": [facts not found in the evidence]}."},
            {"role": "user", "content": f"Question: {question}\n\nEvidence:\n{fmt(collected)}"}]
    resp = llm.chat.completions.create(model=MODEL, messages=msgs, response_format={"type": "json_object"})
    out = json.loads(resp.choices[0].message.content)
    # 근거 ID 검사: 앞의 '### ' 만 떼고, 실제로 준 청크 ID 가 아닌 것은 버리고 기록한다
    raw = [str(i).removeprefix("### ").strip() for i in out.get("evidence_ids", [])]
    out["evidence_ids"] = [i for i in raw if i in collected]
    out["evidence_ids_rejected"] = [i for i in raw if i not in collected]
    return out, resp.usage.model_dump() if resp.usage else None


# ------------------------------------------------------------------ 실행
def is_korean(text):
    return bool(re.search(r"[가-힣]", text))


def ask_message(question, asks, N):
    """되묻기 문장. 원래 질문의 언어로 (한국어 / 그 밖은 영어)."""
    ko = is_korean(question)
    lines = []
    for a in asks:
        if a["status"] == "unrecognized":
            lines.append(f"'{a['name']}'을(를) 찾지 못했습니다. 게임에 표기되는 정확한 이름을 적어 주세요." if ko else
                         f"Could not find '{a['name']}'. Please write the exact in-game name.")
        else:
            mods = sorted(a["candidates"]) if "candidates" in a else [m.removeprefix("mod:") for m in a["mods"]]
            names = [N.mod_display.get(m, m) for m in mods]
            lines.append(f"'{a['name']}'이(가) 여러 모드에 있습니다: {', '.join(names)}. 어느 모드의 것인가요?" if ko else
                         f"'{a['name']}' exists in several mods: {', '.join(names)}. Which one do you mean?")
    return "\n".join(lines)


def resolve(prep, N, mod, log):
    """질문 준비 결과 -> (이름 시작 노드, 모드 네임스페이스, 되물을 것).
    mod: 사용자가 모드 드롭다운에서 고른 모드 이름. 없으면 질문 속 모드 이름으로 채운다."""
    asks, mod_ids = [], []
    for m in ([mod] if mod else prep["mods"]):
        r = N.resolve_mod(m)
        log.append(f"mod({'dropdown' if mod else 'question'}): {json.dumps(r, ensure_ascii=False)}")
        if r["status"] == "ok":
            mod_ids += r["mods"]
        else:
            asks.append(r)
    start = []
    for n in prep["names"]:
        r = N.resolve_item(n, mod_ids)
        log.append(f"name: {json.dumps(r, ensure_ascii=False)}")
        if r["status"] == "ok":
            start += [x for x in r["nodes"] if x not in start]
        else:
            asks.append(r)
    return start, {m.removeprefix("mod:") for m in mod_ids}, asks


def main():
    import sys
    from pipeline.name_resolve import Names
    questions = QUESTIONS if "--v1" in sys.argv else QUESTIONS_V2
    # --mod 이름: 모드 드롭다운을 고른 것과 같다. 질문에 "mod" 가 있으면 그것을 쓴다
    cli_mod = sys.argv[sys.argv.index("--mod") + 1] if "--mod" in sys.argv else None
    chunks, llm = Chunks(), client()
    vec = VectorEntry()
    N = Names(model=vec.model)
    results = []
    for item in questions:
        q, log = item["q"], []
        mod = item.get("mod", cli_mod)
        prep, _ = prepare(llm, MODEL, q)
        log.append(f"prep: {json.dumps(prep, ensure_ascii=False)}")
        name_start, nss, asks = resolve(prep, N, mod, log)
        if asks:
            log.append("ask: 이름 인식 실패 또는 후보 여러 개, 검색하지 않고 되물음")
            results.append({"question": q, "expected": item["expect"], "expected_ids": item["expect_ids"],
                            "mod": mod, "ask": ask_message(q, asks, N), "answer": None, "evidence_ids": [],
                            "log": log})
            print(json.dumps({k: results[-1][k] for k in ("question", "ask", "log")}, ensure_ascii=False, indent=1))
            continue
        if prep["type"] == "list":
            log.append("list: 목록형 경로는 아직 없음, 조회형으로 처리")
        q = prep["question_en"]
        log.append(f"entry(name): {name_start}")
        vhits, vec_start = vec.search(q, chunks, nss or None)
        log.append(f"entry(vector, top{K_FIND}, >= {THETA_FIND}, mods={sorted(nss) or 'all'}): {vhits} -> {vec_start}")
        # 벡터로 들어온 설정 청크의 텍스트에 적힌 아이템 이름 -> 아이템 노드도 시작 노드
        text_start = []
        for cid, sc in vhits:
            if sc >= THETA_FIND and cid.startswith("config:"):
                found, nodes = name_in_text(chunks.by_id[cid]["text"], N, node_namespace(cid))
                log.append(f"entry(name in {cid}): {found} -> {nodes}")
                text_start += [n for n in nodes if n not in text_start]
        start = list(dict.fromkeys(name_start + vec_start + text_start))   # 이름 일치가 우선
        reached, paths = walk(start)
        collected = chunks.for_nodes(reached)
        log.append(f"walk: 노드 {len(reached)}개, 청크 {len(collected)}개")
        explore_code(llm, q, collected, chunks, log, events=[n for n in reached if n.startswith("event:")])
        ans, usage = answer(llm, q, collected)
        results.append({"question": q, "expected": item["expect"], "expected_ids": item["expect_ids"], "mod": mod,
                        "answer": ans.get("answer"), "evidence_ids": ans.get("evidence_ids", []),
                        "evidence_ids_rejected": ans.get("evidence_ids_rejected", []),
                        "common_knowledge_used": ans.get("common_knowledge_used", []),
                        "expected_ids_in_evidence": [i for i in item["expect_ids"] if i in ans.get("evidence_ids", [])],
                        "expected_ids_collected": [i for i in item["expect_ids"] if i in collected],
                        "start_nodes": start, "paths": paths, "log": log, "collected_chunk_ids": sorted(collected),
                        "answer_usage": usage})
        print(json.dumps({k: results[-1][k] for k in ("question", "answer", "evidence_ids", "log")},
                         ensure_ascii=False, indent=1))
    with open(BUILD / "qa_min_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
