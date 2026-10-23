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
SAVE_EVERY = 50    # 묶음 수
FALLBACK_SEQ = [4096, 2048]   # GPU 메모리가 모자라면 이 길이로 잘라 다시 (자르기만, 설계 허용)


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


def encode_or_shorten(model, texts, hashes, cache):
    """긴 청크 하나에서 GPU 메모리가 모자라면 입력 길이 상한을 낮춰 다시 계산하고, 잘린 청크를 기록한다"""
    for seq in [MAX_SEQ] + FALLBACK_SEQ:
        model.max_seq_length = seq
        try:
            v = model.encode(texts, batch_size=len(texts), normalize_embeddings=True, convert_to_numpy=True)
            if seq != MAX_SEQ:
                with open(cache / "shortened.jsonl", "a", encoding="utf-8") as f:
                    for h in hashes:
                        f.write(json.dumps({"hash": h, "max_seq": seq}) + "\n")
            return v
        except (torch.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" not in str(e).lower():
                raise
            torch.cuda.empty_cache()
        finally:
            model.max_seq_length = MAX_SEQ
    raise RuntimeError("GPU 메모리 부족: 가장 짧은 상한에서도 실패")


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
        if c.get("embed", True) and c["hash"] not in have and c["hash"] not in seen:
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
        v = encode_or_shorten(model, [todo[i][1] for i in part], [todo[i][0] for i in part], cache)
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
