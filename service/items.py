"""항목(모드) 메타데이터 적재와 색인.

항목 = 모드. 메타데이터는 덤프 mod.json 레코드 그대로 (chunks.jsonl 의 Mod 청크, 이름·버전·설명·의존성).
색인 텍스트 = 그 청크 텍스트. LLM 이 만든 내용은 넣지 않는다.
Chroma ID = 접두어 없는 노드 ID (mod:<modid>) 로 고정 -> 다시 실행해도 덮어쓰기만 일어난다.

실행: python -m service.items            색인 (항목 수와 색인 건수를 출력)
      python -m service.items --show mekanism   항목 1건의 색인 텍스트 출력 (검증 4.1)
"""
import json
import sys

from service.common import CFG, cached_vector, collection, embed_docs, iter_chunks, short


def load_items():
    """항목 목록: [{id, modid, name, version, description, text}] (이름순)"""
    items = []
    for c in iter_chunks([CFG["items"]["kind"]]):
        try:
            rec = json.loads(c["text"])
        except json.JSONDecodeError:
            rec = {}
        sid = short(c["chunk_id"])
        items.append({"id": sid, "modid": sid.split(":", 1)[1], "name": rec.get("name") or sid,
                      "version": rec.get("version", ""), "description": rec.get("description", ""),
                      "text": c["text"]})
    return sorted(items, key=lambda x: x["name"].lower())


def index_items():
    items = load_items()
    col = collection(CFG["chroma"]["item_collection"], create=True)
    vecs = embed_docs([it["text"] for it in items])
    reused = sum(cached_vector(it["text"]) is not None for it in items)
    for s in range(0, len(items), 500):
        part = items[s:s + 500]
        col.upsert(ids=[it["id"] for it in part], documents=[it["text"] for it in part],
                   embeddings=[v.tolist() for v in vecs[s:s + 500]],
                   metadatas=[{"modid": it["modid"], "name": it["name"], "version": it["version"],
                               "source_type": "항목 메타데이터", "source": f"게임 덤프 mod.json ({it['modid']})"}
                              for it in part])
    print(f"항목 {len(items)}개, 캐시 벡터 재사용 {reused}개, 색인 건수 {col.count()}개")


if __name__ == "__main__":
    if "--show" in sys.argv:
        modid = sys.argv[sys.argv.index("--show") + 1]
        it = next((i for i in load_items() if i["modid"] == modid), None)
        print(it["text"] if it else f"항목 없음: {modid}")
    else:
        index_items()
