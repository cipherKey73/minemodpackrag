"""RAG 서비스 공용: 설정, 팩 정보, Chroma, 임베딩 모델(CPU), LLM.

팩 설정 파일은 환경 변수 PACK_YAML (기본 data/pack.yaml). 서비스 설정은 service/config.yaml.
"""
import hashlib
import json
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load(open(Path(__file__).with_name("config.yaml"), encoding="utf-8"))
PACK_PATH = ROOT / os.environ.get("PACK_YAML", "data/pack.yaml")
EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
STATE_DIR = ROOT / "data" / "service"     # 수집 캐시 등 (git 에 올리지 않음)


class SetupError(Exception):
    """화면에 그대로 보여 줄 안내 (색인 없음, 키 없음 등). 오류 추적은 보여 주지 않는다"""


@lru_cache(maxsize=1)
def pack():
    if not PACK_PATH.exists():
        raise SetupError(f"팩 설정 파일이 없습니다: {PACK_PATH.relative_to(ROOT)}")
    p = yaml.safe_load(open(PACK_PATH, encoding="utf-8"))
    p["prefix"] = f"{p['pack_id']}@{p['pack_version']}|"
    p["build"] = PACK_PATH.parent / "build_v2"
    return p


def short(cid):
    """팩 접두어를 뗀 ID (화면·Chroma ID 에 쓴다)"""
    return cid.split("|", 1)[1] if "|" in cid else cid


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()   # chunks_v2 와 같은 규칙 (임베딩 캐시 열쇠)


def iter_chunks(kinds):
    path = pack()["build"] / "chunks.jsonl"
    if not path.exists():
        raise SetupError("청크 파일이 없습니다. python -m pipeline.chunks_v2 data/pack.yaml 을 먼저 실행하세요.")
    kinds = set(kinds)
    for line in open(path, encoding="utf-8"):
        c = json.loads(line)
        if c["kind"] in kinds:
            yield c


@lru_cache(maxsize=1)
def emb_cache():
    """임베딩 캐시 (내용 해시 -> 벡터). 이미 계산한 벡터를 그대로 쓴다 (재임베딩 없음)"""
    d = pack()["build"] / "emb_cache" / "qwen3-embedding-0.6b"
    if not (d / "hashes.json").exists():
        raise SetupError("임베딩 캐시가 없습니다. python -m pipeline.embed_v2 data/pack.yaml 을 먼저 실행하세요.")
    hashes = json.load(open(d / "hashes.json", encoding="utf-8"))
    return {h: i for i, h in enumerate(hashes)}, np.load(d / "vectors.npy", mmap_mode="r")


def cached_vector(text):
    row, V = emb_cache()
    i = row.get(sha(text))
    return None if i is None else np.asarray(V[i], dtype=np.float32)


@lru_cache(maxsize=1)
def embedder():
    """질문·새 조각 임베딩. CPU 고정 (GPU 메모리를 쓰지 않는다, 2026-10-23 사용자 결정)"""
    from pipeline.step4_embed import load_model
    return load_model(EMBED_MODEL, device="cpu")


def embed_query(text):
    return embedder().encode([text], normalize_embeddings=True, prompt_name="query")[0].astype(np.float32)


def embed_docs(texts, batch=8):
    """문서 조각 벡터: 캐시에 있으면 그대로, 없으면 CPU 로 작은 묶음씩 계산"""
    out, todo = [None] * len(texts), []
    for i, t in enumerate(texts):
        v = cached_vector(t)
        if v is None:
            todo.append(i)
        else:
            out[i] = v
    for s in range(0, len(todo), batch):
        part = todo[s:s + batch]
        vs = embedder().encode([texts[i] for i in part], normalize_embeddings=True, batch_size=batch)
        for i, v in zip(part, vs):
            out[i] = v.astype(np.float32)
    return out


@lru_cache(maxsize=1)
def chroma():
    import chromadb
    return chromadb.PersistentClient(path=str(ROOT / CFG["chroma"]["dir"]))


def collection(name, create=False):
    """create=False 면 없을 때 None (화면이 '색인 없음' 안내를 띄운다)"""
    if create:
        return chroma().get_or_create_collection(name, metadata={"hnsw:space": "cosine"}, embedding_function=None)
    try:
        return chroma().get_collection(name, embedding_function=None)
    except Exception:
        return None


def check_key():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    if not os.environ.get("GMS_KEY"):
        raise SetupError("API 키(GMS_KEY)가 설정되지 않았습니다. .env.example 을 복사해 .env 에 키를 넣어 주세요.")


@lru_cache(maxsize=1)
def llm():
    check_key()
    from pipeline import qa_min
    return qa_min.client()


def model_name():
    from pipeline import qa_min
    return qa_min.MODEL


def llm_json(system, user, retries=2):
    """JSON 한 개를 돌려받는 LLM 호출. 파싱에 실패하면 다시 묻는다"""
    last = None
    for _ in range(retries + 1):
        resp = llm().chat.completions.create(
            model=model_name(), response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        try:
            return json.loads(resp.choices[0].message.content)
        except (json.JSONDecodeError, TypeError) as e:
            last = e
    raise RuntimeError(f"LLM 이 JSON 을 돌려주지 않았습니다: {last}")


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")
