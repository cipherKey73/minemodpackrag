"""임베딩 후보 비교: 질문마다 정답 근거 청크가 벡터 검색 몇 위인지 -> data/build/embed_compare.json

질문과 정답 근거 ID 는 사용자가 정한 것만 쓴다 (qa_min.QUESTIONS).

실행: python -m pipeline.embed_compare
"""
import json

import numpy as np

from pipeline.common import BUILD
from pipeline.qa_min import QUESTIONS
from pipeline.step4_embed import load_model, tag

MODELS = {
    "BAAI/bge-m3": {},                                   # 질문에 지시문 없음
    "Qwen/Qwen3-Embedding-0.6B": {"prompt_name": "query"},  # 모델 카드의 질문용 지시문
}


def main():
    out = {}
    for name, qkw in MODELS.items():
        base = BUILD / f"vectors_{tag(name)}_mekanism"
        if not (base.parent / (base.name + ".npy")).exists():
            print("없음:", base)
            continue
        V = np.load(base.parent / (base.name + ".npy"))
        meta = json.load(open(base.parent / (base.name + ".ids.json"), encoding="utf-8"))
        ids = meta["chunk_ids"]
        model = load_model(name)
        res = []
        for q in QUESTIONS:
            qv = model.encode([q["q"]], normalize_embeddings=True, **qkw)[0]
            s = V @ qv
            order = np.argsort(-s)
            rank = {ids[i]: r + 1 for r, i in enumerate(order)}
            res.append({
                "question": q["q"],
                "expected": {e: rank.get(e) for e in q["expect_ids"]},
                "top10": [(ids[i], round(float(s[i]), 3)) for i in order[:10]],
            })
        out[name] = {"chunks": len(ids), "embed_seconds": meta["seconds"], "results": res}
        del model
    with open(BUILD / "embed_compare.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
