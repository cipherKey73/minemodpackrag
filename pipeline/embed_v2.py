"""chunks_v2 임베딩 (Qwen3-Embedding-0.6B, 로컬). 벡터는 청크 내용 해시 기준 캐시에 쌓는다.

캐시: <build_v2>/emb_cache/<모델>/vectors.npy + hashes.json (같은 줄 순서). 이미 있는 해시는 다시 계산하지 않는다
-> ID 규칙이나 DB 구성이 바뀌어도, 다른 팩이 같은 내용을 가져와도 재임베딩 없음.
묶음 크기와 중간 저장은 step4_embed.py 와 같은 방식 (token_budget, 16 GB VRAM 기준 4096).

실행: python -m pipeline.embed_v2 data/pack.yaml [--token_budget 4096]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from pipeline.step4_embed import MAX_SEQ, load_model, tag

MODEL = "Qwen/Qwen3-Embedding-0.6B"
SAVE_EVERY = 300   # 묶음 수


def load_cache(d):
    if (d / "hashes.json").exists():
        hashes = json.load(open(d / "hashes.json", encoding="utf-8"))
        return hashes, np.load(d / "vectors.npy")
    return [], None


def save_cache(d, hashes, vecs):
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "vectors.tmp.npy", vecs)
    (d / "vectors.tmp.npy").replace(d / "vectors.npy")
    (d / "hashes.json").write_text(json.dumps(hashes), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("--token_budget", type=int, default=4096)
    args = ap.parse_args()
    build = Path(args.pack).parent / "build_v2"
    cache = build / "emb_cache" / tag(MODEL)
    hashes, vecs = load_cache(cache)
    have = set(hashes)
    todo, seen = [], set()
    for line in open(build / "chunks.jsonl", encoding="utf-8"):
        c = json.loads(line)
        if c["hash"] not in have and c["hash"] not in seen:
            seen.add(c["hash"])
            todo.append((c["hash"], c["text"]))
    print("캐시", len(hashes), "새로 계산", len(todo), flush=True)
    if not todo:
        return
    model = load_model(MODEL)
    tok = model.tokenizer
    dim = model.get_sentence_embedding_dimension()
    if vecs is None:
        vecs = np.zeros((0, dim), dtype=np.float32)
    lens = [min(MAX_SEQ, len(tok(t, add_special_tokens=True, truncation=False)["input_ids"])) for _, t in todo]
    order = sorted(range(len(todo)), key=lambda i: lens[i])
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * lens[i] > args.token_budget:
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    t0, new_h, new_v = time.time(), [], []
    for b, part in enumerate(batches):
        v = model.encode([todo[i][1] for i in part], batch_size=len(part), normalize_embeddings=True,
                         convert_to_numpy=True)
        new_h += [todo[i][0] for i in part]
        new_v.append(v.astype(np.float32))
        if (b + 1) % SAVE_EVERY == 0 or b + 1 == len(batches):
            hashes += new_h
            vecs = np.concatenate([vecs] + new_v)
            save_cache(cache, hashes, vecs)
            new_h, new_v = [], []
            print(f"묶음 {b + 1}/{len(batches)} {round(time.time() - t0)}s 최대 VRAM "
                  f"{round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)} GB", flush=True)
    print("완료", len(hashes), "벡터", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
