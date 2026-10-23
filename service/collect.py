"""외부 문서 수집과 색인 (검색어 추출, 후보 선별·수집, 청킹·색인).

문서 출처: 팩에서 뽑아 둔 문서 묶음 (jar 안 가이드 GuideEntry, 팩 퀘스트 Quest).
외부 호출이 어려울 때는 미리 준비한 문서 묶음으로 수집을 대신한다.
묶음 검색은 이미 계산한 벡터(임베딩 캐시)로 한다. 본문은 원문 그대로 저장하고 LLM 이 쓴 내용은 넣지 않는다.

흐름: 프롬프트 1(검색어) -> 검색어마다 묶음 검색 -> 프롬프트 2(후보 선별) -> 선택 문서 + 항목 자체 문서
      -> 청크 크기·중복으로 분할 -> documents 컬렉션 (ID = 항목ID:문서ID:순번)
이미 수집한 (항목, 검색어) 는 다시 수집하지 않는다 (data/service/collect_cache.json).

관리 명령: python -m service.collect --stats     조각 수·문서 수·청크 설정별 조각 수
           python -m service.collect --reindex   수집한 문서를 지금 config 의 청크 크기·중복으로 다시 색인
           python -m service.collect --reset     documents 컬렉션과 수집 캐시를 비움
"""
import json
import re
from functools import lru_cache

import numpy as np

from service.common import (CFG, STATE_DIR, cached_vector, collection, embed_docs, embed_query, iter_chunks,
                            llm_json, now, pack, short)

CACHE_PATH = STATE_DIR / "collect_cache.json"
ALL = "all"     # 항목을 고르지 않았을 때의 항목 ID
_NS = re.compile(r"\(([a-z0-9_.-]+):[a-z0-9_./-]+\)")


@lru_cache(maxsize=1)
def bundle():
    """문서 묶음: 문서마다 제목·원문 출처·관련 모드, 그리고 캐시 벡터"""
    from service.items import load_items
    modids = {it["modid"] for it in load_items()}
    docs, vecs = [], []
    for c in iter_chunks(CFG["documents"]["bundle_kinds"]):
        v = cached_vector(c["text"])
        if v is None:
            continue
        sid = short(c["chunk_id"])
        first = c["text"].split("\n", 1)[0].strip()
        if c["kind"] == "GuideEntry":
            mod_key, _, path = sid.removeprefix("guide:").partition("/")
            mods = [mod_key.split("@", 1)[0]]
            source, stype = f"{mod_key} jar 안 {path}", "외부 문서(가이드)"
        else:
            mods = sorted({m for m in _NS.findall(c["text"]) if m in modids})
            source = f"FTB Quests 퀘스트 파일 ({pack()['pack_name']} {pack()['pack_version']}) {sid}"
            stype = "외부 문서(퀘스트)"
        docs.append({"doc_id": sid, "title": first, "mods": mods, "source": source, "source_type": stype,
                     "text": c["text"]})
        vecs.append(v)
    return docs, np.vstack(vecs)


# ------------------------------------------------------------------ 프롬프트 1: 검색어 추출
PROMPT1 = """You are an expert player and guide writer for the Minecraft modpack {pack}.
Players ask you questions about a mod in this pack. Before answering, you look things up in the pack's documents:
the in-game guide books of each mod and the pack's quest book (all written in English).
Write search queries that would find the guide pages or quests containing the answer.
- Write each query in English, short (2-6 words), using in-game names the documents would use.
- Cover different parts of the question with different queries. At most {n} queries.
- Do not answer the question.
Return only JSON: {{"queries": ["...", "..."]}}"""


def extract_queries(item, question):
    p = pack()
    n = CFG["collect"]["max_queries"]
    user = (f"Selected mod: {item['name']} ({item['modid']})\nMod description: {item['description']}\n"
            if item else "Selected mod: none (whole modpack)\n") + f"Question: {question}"
    out = llm_json(PROMPT1.format(pack=f"{p['pack_name']} {p['pack_version']}", n=n), user)
    qs = [str(q).strip() for q in out.get("queries", []) if str(q).strip()][:n]
    if item:   # 항목 자체를 다룬 문서는 항상 검색 대상
        qs = [item["name"]] + [q for q in qs if q.lower() != item["name"].lower()]
    return qs


# ------------------------------------------------------------------ 묶음 검색
def search_bundle(query, k):
    docs, V = bundle()
    s = V @ embed_query(query)
    return [docs[i] | {"score": round(float(s[i]), 3)} for i in np.argsort(-s)[:k]]


# ------------------------------------------------------------------ 프롬프트 2: 후보 선별
PROMPT2 = """You are an expert on the Minecraft modpack {pack}. You pick which documents to keep for answering a
player's question. You see only each candidate's title, related mods and the start of its text.
Keep a candidate only if it is likely to contain facts needed for the question. Drop off-topic or duplicate ones.
Return only JSON: {{"selected": [candidate numbers]}}"""


def select_candidates(item, question, cands):
    p = pack()
    n = CFG["collect"]["summary_chars"]
    lines = [f"[{i}] {c['title']} | mods: {', '.join(c['mods']) or '-'} | {c['text'][:n].replace(chr(10), ' ')}"
             for i, c in enumerate(cands)]
    user = (f"Selected mod: {item['name'] if item else 'none'}\nQuestion: {question}\n\nCandidates:\n"
            + "\n".join(lines))
    out = llm_json(PROMPT2.format(pack=f"{p['pack_name']} {p['pack_version']}"), user)
    keep = {int(x) for x in out.get("selected", []) if str(x).isdigit() and int(x) < len(cands)}
    return [c for i, c in enumerate(cands) if i in keep]


# ------------------------------------------------------------------ 분할·색인
def split(text):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    d = CFG["documents"]
    sp = RecursiveCharacterTextSplitter(chunk_size=d["chunk_size"], chunk_overlap=d["chunk_overlap"])
    return sp.split_text(text) or [text]


def index_docs(item_id, docs, query_of):
    """문서를 분할해 documents 컬렉션에 넣는다. 이미 그 항목으로 넣은 문서는 건너뛴다. 넣은 조각 수"""
    col = collection(CFG["chroma"]["doc_collection"], create=True)
    d = CFG["documents"]
    added = 0
    for doc in docs:
        if col.get(where={"$and": [{"item_id": item_id}, {"doc_id": doc["doc_id"]}]}, limit=1)["ids"]:
            continue
        pieces = split(doc["text"])
        vecs = embed_docs(pieces)
        col.upsert(ids=[f"{item_id}:{doc['doc_id']}:{i}" for i in range(len(pieces))], documents=pieces,
                   embeddings=[v.tolist() for v in vecs],
                   metadatas=[{"item_id": item_id, "doc_id": doc["doc_id"], "seq": i, "title": doc["title"],
                               "source": doc["source"], "source_type": doc["source_type"],
                               "related_mods": ",".join(doc["mods"]), "query": query_of.get(doc["doc_id"], ""),
                               "collected_at": now(), "chunk_size": d["chunk_size"],
                               "chunk_overlap": d["chunk_overlap"]} for i in range(len(pieces))])
        added += len(pieces)
    return added


def _load_cache():
    return json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}


def _save_cache(cache):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")


def collect(item, question, progress=lambda msg: None):
    """질문 하나에 대한 수집. 화면·검증용 기록을 돌려준다"""
    item_id = item["id"] if item else ALL
    cache = _load_cache()
    qkey = f"question|{item_id}|{question.strip()}"
    if qkey in cache:   # 같은 질문이면 검색어도 다시 뽑지 않는다 (같은 검색어 -> 수집 캐시가 모두 맞음)
        queries = cache[qkey]["queries"]
    else:
        progress("검색어를 뽑는 중 (프롬프트 1)")
        queries = extract_queries(item, question)
        cache[qkey] = {"at": now(), "queries": queries}
        _save_cache(cache)
    k = CFG["collect"]["candidates_per_query"]
    todo = [q for q in queries if f"{item_id}|{q.lower()}" not in cache]
    rec = {"queries": queries, "cached_queries": [q for q in queries if q not in todo],
           "own": [], "selected": [], "rejected": [], "indexed_pieces": 0}
    if not todo:
        progress("이미 수집한 검색어라 수집을 건너뜀")
        return rec
    progress(f"문서 묶음에서 후보 찾는 중 (검색어 {len(todo)}개)")
    pool, query_of = {}, {}
    for q in todo:
        for c in search_bundle(q, k):
            pool.setdefault(c["doc_id"], c)
            query_of.setdefault(c["doc_id"], q)
    own = []
    if item and item["name"] in todo:   # 항목 자체 문서: 그 모드에 속한 상위 문서는 선별 없이 항상
        own = [c for c in search_bundle(item["name"], k * 4) if item["modid"] in c["mods"]][:CFG["collect"]["own_docs"]]
        for c in own:
            pool.setdefault(c["doc_id"], c)
            query_of.setdefault(c["doc_id"], item["name"])
    own_ids = {c["doc_id"] for c in own}
    cands = [c for did, c in pool.items() if did not in own_ids]
    progress(f"후보 {len(cands)}개 중 고르는 중 (프롬프트 2)")
    chosen = select_candidates(item, question, cands) if cands else []
    chosen_ids = {c["doc_id"] for c in chosen}
    rec["own"] = [c["title"] for c in own]
    rec["selected"] = [c["title"] for c in chosen]
    rec["rejected"] = [c["title"] for c in cands if c["doc_id"] not in chosen_ids]
    progress(f"문서 {len(own) + len(chosen)}개를 나눠 색인하는 중")
    rec["indexed_pieces"] = index_docs(item_id, own + chosen, query_of)
    for q in todo:
        cache[f"{item_id}|{q.lower()}"] = {
            "at": now(), "selected": [d for d in own_ids | chosen_ids if query_of.get(d) == q],
            "rejected": [c["doc_id"] for c in cands if c["doc_id"] not in chosen_ids and query_of.get(c["doc_id"]) == q]}
    _save_cache(cache)
    return rec


# ------------------------------------------------------------------ 관리 명령 (검증 4.2: 청크 크기를 바꿔 다시 색인)
def stats():
    col = collection(CFG["chroma"]["doc_collection"])
    if col is None:
        return {"pieces": 0, "docs": 0, "by_size": {}}
    metas = col.get(include=["metadatas"])["metadatas"]
    by_size = {}
    for m in metas:
        k = f"{m.get('chunk_size')}/{m.get('chunk_overlap')}"
        by_size[k] = by_size.get(k, 0) + 1
    return {"pieces": len(metas), "docs": len({(m["item_id"], m["doc_id"]) for m in metas}), "by_size": by_size}


def reindex():
    """이미 수집한 문서를 지금 설정(chunk_size, chunk_overlap)으로 다시 나눠 색인한다. LLM 호출·수집 캐시 변화 없음"""
    col = collection(CFG["chroma"]["doc_collection"])
    if col is None or not col.count():
        print("documents 컬렉션이 비어 있습니다. 화면에서 질문을 먼저 하세요.")
        return
    before = stats()
    got = col.get(include=["metadatas"])
    docs = {}
    for cid, m in zip(got["ids"], got["metadatas"]):
        docs.setdefault((m["item_id"], m["doc_id"]), {"ids": [], "query": m.get("query", "")})["ids"].append(cid)
    by_id = {d["doc_id"]: d for d in bundle()[0]}
    for (item_id, doc_id), v in docs.items():
        if doc_id not in by_id:
            continue
        col.delete(ids=v["ids"])
        index_docs(item_id, [by_id[doc_id]], {doc_id: v["query"]})
    after = stats()
    d = CFG["documents"]
    print(f"문서 {after['docs']}개 다시 색인 (chunk_size {d['chunk_size']}, chunk_overlap {d['chunk_overlap']})")
    print(f"조각 수 {before['pieces']} -> {after['pieces']}  (이전 설정별 {before['by_size']}, 지금 {after['by_size']})")


def reset():
    """documents 컬렉션과 수집 캐시를 비운다 (다음 질문부터 처음부터 다시 수집)"""
    try:
        chroma_name = CFG["chroma"]["doc_collection"]
        from service.common import chroma
        chroma().delete_collection(chroma_name)
    except Exception:
        pass
    if CACHE_PATH.exists():
        CACHE_PATH.unlink()
    print("documents 컬렉션과 수집 캐시(data/service/collect_cache.json)를 비웠습니다.")


if __name__ == "__main__":
    import sys
    if "--reindex" in sys.argv:
        reindex()
    elif "--reset" in sys.argv:
        reset()
    else:   # --stats
        print(json.dumps(stats(), ensure_ascii=False))
