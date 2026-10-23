"""조건 기반 항목 탐색.

자연어 조건 -> item_meta 컬렉션 유사도 검색으로 후보 -> LLM 이 메타데이터에 비추어 조건에 맞는 항목만 고른다.
고른 이유는 메타데이터에 있는 내용만 쓰게 한다. 결과는 화면에 카드로, 카드를 누르면 그 항목 대화로 이어진다.
"""
from service.common import CFG, SetupError, collection, embed_query, llm_json, pack

PROMPT = """You are an expert on the Minecraft modpack {pack}. A player describes the kind of mod they want.
You get candidate mods with their metadata (name, version, description, dependencies) from the pack.
Keep only candidates whose metadata clearly matches every condition. Do not use outside knowledge about a mod;
if the metadata does not show that a condition holds, drop the candidate.
For each kept mod, write a short reason in Korean that quotes what in the metadata matches.
Return only JSON: {{"matches": [{{"id": "<candidate id>", "reason": "..."}}]}}"""


def explore(condition):
    col = collection(CFG["chroma"]["item_collection"])
    if col is None or not col.count():
        raise SetupError("항목 색인이 없습니다. python -m service.items 를 먼저 실행하세요.")
    res = col.query(query_embeddings=[embed_query(condition).tolist()], n_results=CFG["explore"]["candidates"])
    cands = {cid: (doc, meta) for cid, doc, meta in zip(res["ids"][0], res["documents"][0], res["metadatas"][0])}
    p = pack()
    user = f"Condition: {condition}\n\nCandidates:\n" + "\n".join(f"- id: {cid}\n  {doc}" for cid, (doc, _) in cands.items())
    out = llm_json(PROMPT.format(pack=f"{p['pack_name']} {p['pack_version']}"), user)
    keep = []
    for m in out.get("matches", []):
        cid = str(m.get("id", "")).strip()
        if cid in cands:   # 후보에 없는 ID 는 버린다
            keep.append({"id": cid, "name": cands[cid][1]["name"], "reason": str(m.get("reason", ""))})
    return {"candidates": len(cands), "matches": keep}
