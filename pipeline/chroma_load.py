"""그래프 검색 입구 벡터를 Chroma 에 넣는다 (2026-10-23 사용자 결정: 설계의 Vector DB = Chroma).

다시 임베딩하지 않는다. data/build_v2/emb_cache 의 Qwen3 벡터를 그대로 옮긴다 (GPU 안 씀).
컬렉션 graph_entry: 질문 벡터 입구 후보 청크 (qa_v2.ENTRY_KINDS), id = chunk_id, 거리 = cosine
메타데이터: ns (모드 네임스페이스), kind (청크 종류), packguide (팩 가이드 여부) -> 모드 좁히기·종류 거르기에 씀
같은 폴더 data/chroma 의 item_meta, documents 컬렉션은 화면 스레드(service/)가 만든다.

실행: python -m pipeline.chroma_load data/pack.yaml
"""
import sys
import time

from pipeline import qa_v2
from pipeline.qa_v2 import short, ns_of

CHROMA_DIR = qa_v2.BUILD.parent / "chroma"
COLLECTION = "graph_entry"


def collection(create=False):
    import chromadb
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if create:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
        return client.create_collection(COLLECTION, embedding_function=None, configuration={
            "hnsw": {"space": "cosine", "ef_construction": 200, "ef_search": 256, "max_neighbors": 32}})
    return client.get_collection(COLLECTION, embedding_function=None)


def main():
    t = time.time()
    chunks = qa_v2.Chunks()
    col = collection(create=True)
    ids = chunks.vec_ids
    B = 5000
    for i in range(0, len(ids), B):
        part = ids[i:i + B]
        col.add(ids=part, embeddings=chunks.V[i:i + B].tolist(),
                metadatas=[{"ns": ns_of(c), "kind": chunks.by_id[c]["kind"],
                            "packguide": short(c).startswith("guide:kubejs")} for c in part])
        print(f"{i + len(part):,}/{len(ids):,}", flush=True)
    print(f"graph_entry {col.count():,}개, {time.time() - t:.0f}초 -> {CHROMA_DIR}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
