"""chunks_v2 임베딩 (Qwen3-Embedding-0.6B, 로컬). 벡터는 청크 내용 해시 기준 캐시에 쌓는다.

캐시: <build_v2>/emb_cache/<모델>/vectors.npy + hashes.json (같은 줄 순서). 이미 있는 해시는 다시 계산하지 않는다
-> ID 규칙이나 DB 구성이 바뀌어도, 다른 팩이 같은 내용을 가져와도 재임베딩 없음.
묶음 크기는 빈 GPU 메모리에 맞추고, 그래도 넘치면 묶음을 반으로 나누고, 한 개도 안 들어가면 입력을 잘라 다시 계산한다.

실행: python -m pipeline.embed_v2 data/pack.yaml [--token_budget 상한]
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
TOKENS_PER_GB = 512    # 묶음 토큰 수 / 빈 GPU 메모리. 넘치면 encode_or_shorten 이 묶음을 반으로 나눈다
FALLBACK_SEQ = [4096, 2048]
SEQ_CAP = MAX_SEQ        # main 에서 빈 GPU 메모리로 정한다   # GPU 메모리가 모자라면 이 길이로 잘라 다시 (자르기만, 설계 허용)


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


def _oom(e):
    return "out of memory" in str(e).lower()   # torch.OutOfMemoryError 와 CUDA AcceleratorError 둘 다


def encode_or_shorten(model, texts, hashes, cache):
    """메모리에 맞춰 계산한다: 묶음이 GPU 에 안 들어가면 반으로 나눠 다시, 한 개도 안 들어가면
    입력 길이 상한을 낮춰 다시 계산하고 잘린 청크를 기록한다"""
    if len(texts) > 1:
        try:
            return model.encode(texts, batch_size=len(texts), normalize_embeddings=True, convert_to_numpy=True)
        except Exception as e:
            if not _oom(e):
                raise
            torch.cuda.empty_cache()
            h = len(texts) // 2
            return np.concatenate([encode_or_shorten(model, texts[:h], hashes[:h], cache),
                                   encode_or_shorten(model, texts[h:], hashes[h:], cache)])
    ladder = [x for x in [MAX_SEQ] + FALLBACK_SEQ if x <= SEQ_CAP]
    for seq in ladder:
        model.max_seq_length = seq
        try:
            v = model.encode(texts, batch_size=len(texts), normalize_embeddings=True, convert_to_numpy=True)
            if seq != ladder[0]:
                with open(cache / "shortened.jsonl", "a", encoding="utf-8") as f:
                    for h in hashes:
                        f.write(json.dumps({"hash": h, "max_seq": seq}) + "\n")
            return v
        except Exception as e:
            if not _oom(e):
                raise
            torch.cuda.empty_cache()
        finally:
            model.max_seq_length = SEQ_CAP
    raise RuntimeError("GPU 메모리 부족: 가장 짧은 상한에서도 실패")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("--token_budget", type=int, default=16384, help="상한. 실제 값은 빈 GPU 메모리로 정한다")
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
    # 묶음 크기를 지금 비어 있는 GPU 메모리에 맞춘다 (모델을 올린 뒤 남은 양 기준, 1 GB 당 TOKENS_PER_GB 토큰)
    free = torch.cuda.mem_get_info()[0] / 2 ** 30
    budget = max(512, min(args.token_budget, int(free * TOKENS_PER_GB)))
    # 한 청크의 길이 상한도 같은 기준으로 (긴 청크 하나에서 CUDA 오류가 나면 프로세스 안에서 되살릴 수 없어서 미리 막는다)
    global SEQ_CAP
    SEQ_CAP = max([x for x in [MAX_SEQ] + FALLBACK_SEQ if x <= budget] or [min(FALLBACK_SEQ)])
    model.max_seq_length = SEQ_CAP
    print(f"GPU 빈 메모리 {free:.1f} GB -> 묶음 토큰 상한 {budget}, 청크 길이 상한 {SEQ_CAP}", flush=True)
    tok = model.tokenizer
    dim = model.get_sentence_embedding_dimension()
    if vecs is None:
        vecs = np.zeros((0, dim), dtype=np.float32)
    full = [len(tok(t, add_special_tokens=True, truncation=False)["input_ids"]) for _, t in todo]
    lens = [min(SEQ_CAP, n) for n in full]
    cut = [(todo[i][0], n) for i, n in enumerate(full) if n > SEQ_CAP]
    if cut:   # 상한에서 잘리는 청크 기록 (자르기만, 설계 허용)
        with open(cache / "shortened.jsonl", "a", encoding="utf-8") as f:
            for h, n in cut:
                f.write(json.dumps({"hash": h, "tokens": n, "max_seq": SEQ_CAP}) + "\n")
        print(f"길이 상한에서 잘리는 청크 {len(cut)}개 -> shortened.jsonl", flush=True)
    order = sorted(range(len(todo)), key=lambda i: lens[i])
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * lens[i] > budget:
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
