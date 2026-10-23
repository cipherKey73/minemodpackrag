"""4단계. 임베딩 (로컬 무료 모델) -> data/build/vectors_<모델>.npy, data/build/vectors_<모델>.ids.json

입력: data/build/chunks.jsonl 의 text 그대로.
--scope mekanism 이면 node_ids 가 Mekanism 4종 범위인 청크만 (후보 비교용).

실행: python -m pipeline.step4_embed --model BAAI/bge-m3 --scope mekanism
      python -m pipeline.step4_embed --model Qwen/Qwen3-Embedding-0.6B --scope mekanism
"""
import argparse
import json
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from pipeline.common import BUILD, ROOT
from pipeline.qa_min import in_scope

MODEL_DIR = ROOT / "data" / "models"
MAX_SEQ = 8192          # 설계: 로컬 후보는 입력 8k 이상. 더 긴 청크는 모델이 잘라낸다 (길이 자르기만 허용)


def tag(model_name):
    return model_name.split("/")[-1].lower()


def load_model(name, device=None):
    # GPU 가 없으면(드라이버 오류로 빠졌을 때 등) CPU 로. 질문 벡터처럼 짧은 입력은 CPU 로도 충분하다
    # device="cpu": 질문 처리처럼 GPU 가 필요 없는 곳에서 고정 (2026-10-23 사용자 결정)
    gpu = torch.cuda.is_available() if device is None else device == "cuda"
    m = SentenceTransformer(name, device="cuda" if gpu else "cpu", cache_folder=str(MODEL_DIR),
                            model_kwargs={"torch_dtype": torch.float16 if gpu else torch.float32,
                                          "attn_implementation": "sdpa"})
    m.max_seq_length = MAX_SEQ
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--scope", choices=["mekanism", "all"], default="mekanism")
    ap.add_argument("--no_code", action="store_true")
    ap.add_argument("--token_budget", type=int, default=4096,
                    help="한 묶음의 (청크 수 x 가장 긴 청크 토큰 수) 상한. 16384 에서 GPU 가 멈춘 적이 있어 4096")
    args = ap.parse_args()

    chunks = [json.loads(l) for l in open(BUILD / "chunks.jsonl", encoding="utf-8")]
    if args.scope == "mekanism":
        chunks = [c for c in chunks if any(in_scope(n) for n in c["node_ids"])]
    # 청크의 embed 표시를 따른다 (코드·KubeJS 는 false)
    chunks = [c for c in chunks if c.get("embed", True)]
    if args.no_code:
        # 코드(Class·Method)는 임베딩하지 않는 안을 시험할 때. KubeJS Script 는 남긴다
        chunks = [c for c in chunks if c["chunk_id"].split(":")[0] not in ("class", "method")]
    # 길이순으로 묶어 패딩 낭비를 줄인다 (저장 순서는 원래 순서)
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]["text"]))
    model = load_model(args.model)
    t0 = time.time()
    vecs = np.zeros((len(chunks), model.get_sentence_embedding_dimension()), dtype=np.float32)
    # 묶음 크기를 토큰 예산으로 정한다: 긴 청크는 적게, 짧은 청크는 많이.
    # VRAM 16 GB 를 넘으면 공유 메모리로 넘쳐 크게 느려지므로 예산을 작게 둔다.
    tok = model.tokenizer
    lens = {i: min(MAX_SEQ, len(tok(chunks[i]["text"], add_special_tokens=True,
                                     truncation=False)["input_ids"])) for i in order}
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * lens[i] > args.token_budget:
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    out = BUILD / f"vectors_{tag(args.model)}_{args.scope}{'_nocode' if args.no_code else ''}"
    # 중간 저장: 도중에 멈춰도 다시 실행하면 이어서 한다 (청크 ID 목록이 같을 때만)
    ckpt = out.parent / (out.name + ".partial.npz")
    ids = [c["chunk_id"] for c in chunks]
    done_b = 0
    if ckpt.exists():
        z = np.load(ckpt, allow_pickle=True)
        if list(z["ids"]) == ids and int(z["budget"]) == args.token_budget:
            vecs, done_b = z["vecs"], int(z["done"])
            print("resume from batch", done_b, "/", len(batches))
    for b in range(done_b, len(batches)):
        part = batches[b]
        v = model.encode([chunks[i]["text"] for i in part], batch_size=len(part),
                         normalize_embeddings=True, convert_to_numpy=True)
        vecs[part] = v
        if (b + 1) % 500 == 0:
            np.savez(ckpt, vecs=vecs, ids=np.array(ids, dtype=object), done=b + 1, budget=args.token_budget)
            print(f"batch {b + 1}/{len(batches)} {round(time.time() - t0)}s "
                  f"peak {round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)} GB", flush=True)
    dt = time.time() - t0
    np.save(out.parent / (out.name + ".npy"), vecs)
    with open(out.parent / (out.name + ".ids.json"), "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "scope": args.scope, "max_seq_length": MAX_SEQ,
                   "seconds": round(dt, 1), "chunk_ids": [c["chunk_id"] for c in chunks]}, f)
    ckpt.unlink(missing_ok=True)
    print(args.model, len(chunks), "chunks", round(dt, 1), "s", "peak VRAM GB",
          round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))


if __name__ == "__main__":
    main()
