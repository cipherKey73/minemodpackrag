"""그래프 v2 질문 처리 (작동 확인용). qa_min.py 의 흐름을 v2 ID·관계 이름에 맞춘 것.

1. 질문 준비 (question_prep, LLM 1회) -> 이름·모드
2. 입구: 이름 정확 일치(Item·Block name_en, 실패 때만 이름 임베딩) + 색인 청크 벡터 검색 (임베딩 캐시)
3. 따라가기: FOLLOW 관계로 MAX_HOPS 걸음. JeiSlotList(칸 목록)는 걸음 수에 넣지 않고 바로 넘어간다
4. 근거: 도착 노드의 청크(chunks.jsonl) + 코드 노드(Class·Method)의 source 원문 (코드는 임베딩 안 함, 근거로만)
5. 코드 도구: find_definition (클래스 사슬 superclass·interfaces[] 따라, 받은 소스 파일 grep) 최대 3회
6. 답변 LLM 1회

실행: python -m pipeline.qa_v2 data/pack.yaml "질문" ["질문" ...]
      python -m pipeline.qa_v2 data/pack.yaml --file "<검증 질문.txt>"
출력: <pack 폴더>/build_v2/qa_v2_results.json
"""
import json
import os
import time
import re
import sys
from pathlib import Path

import numpy as np
import yaml
from dotenv import load_dotenv

# 팩 설정: 명령줄 첫 인자 (python -m pipeline.qa_v2 data/pack.yaml ...), 다른 곳에서 import 하면 환경 변수 PACK_YAML 또는 data/pack.yaml
PACK_PATH = Path(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith((".yaml", ".yml"))
                 else os.environ.get("PACK_YAML", Path(__file__).resolve().parent.parent / "data" / "pack.yaml"))
PACK = yaml.safe_load(open(PACK_PATH, encoding="utf-8"))
load_dotenv(PACK.get("env_file"))

from pipeline import neo4j_http  # noqa: E402
neo4j_http.DB = PACK["neo4j_database"]
from pipeline.neo4j_http import run  # noqa: E402
from pipeline import qa_min  # noqa: E402
from pipeline.question_prep import prepare  # noqa: E402

BUILD = PACK_PATH.parent / "build_v2"
PFX = f"{PACK['pack_id']}@{PACK['pack_version']}|"
SOURCES = Path(PACK["sources_dir"])
EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
CFG = yaml.safe_load(open(Path(__file__).with_name("retrieval_config.yaml"), encoding="utf-8"))
for _sec, _vals in (CFG.pop("experiments", None) or {}).items():   # 시험용(꺼 둠) 구역을 같은 이름 구역에 합침
    CFG.setdefault(_sec, {}).update(_vals)
# 실험용 덮어쓰기: --set entry.k_find=30 (여러 번 가능). 파일은 그대로 두고 이번 실행만 바꾼다
for _i, _a in enumerate(sys.argv):
    if _a == "--set":
        _k, _v = sys.argv[_i + 1].split("=", 1)
        _sec, _key = _k.split(".", 1)
        CFG[_sec][_key] = yaml.safe_load(_v)
K_FIND, THETA_FIND, VEC_WALK = CFG["entry"]["k_find"], CFG["entry"]["theta_find"], CFG["entry"]["vec_walk"]
K_MOD, THETA_MOD = CFG["entry"].get("k_mod", 0), CFG["entry"].get("theta_mod", 0.0)
K_BM25 = CFG["entry"].get("k_bm25", 0)
# 질문 속 모드가 확실하면 벡터 입구를 그 모드(+애드온) + 바닐라 + 팩 퀘스트·팩 가이드로 좁힌다 (2026-10-23 사용자 제안, 시험)
MOD_SCOPE = CFG["entry"].get("mod_scope", False)   # false | rule (코드 확인만) | llm (질문 준비 scope + 코드 확인)
# 모드 이름 글자 비교 (2026-10-23 사용자 결정): 소문자·글자/숫자만 남겨 비교, 같으면 일치, 아니면 글자 유사도 >= MOD_CHAR
MOD_CHAR = CFG["entry"].get("mod_char", 0.9)
# 아이템 이름 글자 비교 (2026-10-23 사용자 승인, 시험): 정확 일치 -> 정규화 일치 -> 글자 유사도 >= ITEM_CHAR -> 이름 임베딩
# 정규화한 이름이 ITEM_MIN_LEN 글자보다 짧으면 글자 유사도는 쓰지 않는다 (crusher / crushed 처럼 짧으면 쉽게 높아짐)
ITEM_CHAR, ITEM_MIN_LEN = CFG["entry"].get("item_char", 0), CFG["entry"].get("item_min_len", 8)


def norm_name(x):
    """소문자, 글자·숫자만, 단어 끝 복수형 s 제거 (Steel Ingots -> steelingot)"""
    words = re.findall(r"[a-z0-9]+", x.lower())
    return "".join(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words)
# 설정 키 형제 (2026-10-23 사용자 결정): 도착한 설정 키와 같은 파일·같은 구역의 키가 SIB_MAX 개 이하면 같이 가져온다
SIB_MAX = CFG["walk"].get("config_siblings", 0)
# 질문 벡터·BM25 가 찾을 청크 종류 (all = 입구 종류 전부). 2026-10-23 사용자 시험: 질문 벡터는 자연어(가이드·퀘스트)만
VEC_KINDS, BM25_KINDS = CFG["entry"].get("vec_kinds", "all"), CFG["entry"].get("bm25_kinds", "all")
# 데이터 다리 (2026-10-23 사용자 승인, 시험): 입구 상위 아이템의 데이터 특징(태그·속성·설정)을 같이 가진 다른 아이템을 입구에 더함
FB = CFG.get("feedback", {})
FB_PIVOTS, FB_RELS = FB.get("pivots", 0), FB.get("relations", [])
MAX_HOPS, H_EDGE = CFG["walk"]["max_hops"], CFG["walk"]["h_edge"]
MAX_NODES = CFG["walk"]["max_nodes"]       # 안전 상한 (허브 규칙이 먼저 거른다)
MAX_CHUNKS = CFG["evidence"]["max_chunks"]     # 답변 LLM 에 넣을 근거 청크 상한
HUB_CAP, HUB_KEEP, HUB_FETCH = CFG["hub"]["hub_cap"], CFG["hub"]["hub_keep"], CFG["hub"]["hub_fetch"]
VECTOR_STORE = CFG["entry"].get("vector_store", "numpy")   # chroma (data/chroma 의 graph_entry) | numpy (emb_cache 직접)
EV = CFG.get("evidence", {})
EV_ORDER, EV_TOKENS = EV.get("order", "walk"), EV.get("max_tokens", 0)
# 레시피에서 칸 목록 너머로 도착한 아이템(재료·결과)은 근거 청크에서 뺀다 (레시피 청크에 이미 ID 가 있음). 도착으로는 친다
EV_SKIP_RECIPE_ITEMS = EV.get("skip_recipe_items", False)
EV_MAX_VEC = EV.get("max_vec", 0)
# 같은 종류 합치기 (2026-10-23 사용자 승인, 시험): merge_from 걸음 이상에서 온 같은 종류 청크는 대표 1개 + "외 N개" 이름 목록
EV_MERGE, EV_MERGE_FROM = EV.get("merge", False), EV.get("merge_from", 2)
EV_HOP_DECAY = EV.get("hop_decay", 0.5)
CODE_FIRST = EV.get("code_first", 8)
CHUNK_TOKENS = EV.get("max_chunk_tokens", 0)   # 청크 하나가 이보다 크면 근거에서 뺀다 (0 = 없음). 쪼개지 않은 큰 파일 대비   # 이름 입구 뒤에 먼저 둘 코드 청크 수
# 간선 두 종류 (2026-10-23 사용자 제안, 시험): pipeline/edge_kinds.yaml 의 terminal 간선으로 온 노드는
# 도착으로만 치고 근거·따라가기에서 뺀다 (도착 ID 가 출발 청크에 이미 적혀 있음). 질문 이름·입구는 예외
EDGE_KINDS = CFG["walk"].get("edge_kinds", False)
TERMINAL = {(e[0], e[1]) for e in yaml.safe_load(open(Path(__file__).with_name("edge_kinds.yaml"), encoding="utf-8"))["edges"]
            if e[4] == "terminal"} if EDGE_KINDS else set()   # order=path 일 때 걸음마다 곱하는 값   # 근거에 넣을 벡터 입구 수 (0 = 전부). 입구로는 전부 친다
MAX_CHUNKS = EV.get("max_chunks", MAX_CHUNKS)
ENTRY_KINDS = {"Item+Block", "Item", "Block", "Mod", "Config", "Quest", "Chapter", "GuideEntry", "PackDataFile",
               "Fluid", "Chemical", "EntityType", "Biome", "Structure", "Enchantment", "MobEffect", "Attribute",
               "Dimension"}
FOLLOW = ["places_block", "input", "output", "catalyst", "render_only", "recipes", "catalysts[].uid",
          "references_config", "block_entity_type", "valid_blocks[]", "instance_class", "class", "superclass",
          "interfaces[]", "TMP_CLASS_METHOD", "loot_table", "codec_json.pools[].entries[].name",
          "codec_json.spawners.<category>[].type", "raw.tasks[].item.id", "raw.rewards[].item.id",
          "raw.dependencies[]", "script"] + [r["path"] for r in yaml.safe_load(
              open(Path(__file__).with_name("graph_schema_v2.yaml"), encoding="utf-8")).get("jar_relations", [])]
SLOT_RELS = ["input", "output", "catalyst", "render_only", "ingredients"]
FORWARD_ONLY = ["class", "instance_class", "superclass", "interfaces[]"]


def short(nid):
    return nid[len(PFX):] if nid.startswith(PFX) else nid


def ns_of(nid):
    local = short(nid)
    kind, _, rest = local.partition(":")
    if kind == "data_file":            # data_file:data/<ns>/<folder>/...
        return rest.split("/")[1]
    if kind == "registry_entry":       # registry_entry:<레지스트리>#<ns>:<path> -> 항목의 ns (레지스트리 ns 가 아님)
        rest = rest.split("#", 1)[-1]
    return re.split(r"[:/#@]", rest, maxsplit=1)[0]


_ENC = None


def n_tokens(text):
    """답변 LLM 에 보내는 근거 크기 확인용 (cl100k 기준)"""
    global _ENC
    if _ENC is None:
        import tiktoken
        _ENC = tiktoken.get_encoding("cl100k_base")
    return len(_ENC.encode(text, disallowed_special=()))


# ------------------------------------------------------------------ 청크와 벡터
_TOK = re.compile(r"[A-Za-z][a-z]+|[A-Z]+(?![a-z])|\d+")


def tokens(text):
    """영문 단어 (camelCase·snake_case·경로를 쪼갬) 소문자. fallDamageReductionRatio -> fall damage reduction ratio"""
    return [t.lower() for t in _TOK.findall(text)]


class Chunks:
    def __init__(self):
        self.by_id, self.by_node = {}, {}
        for line in open(BUILD / "chunks.jsonl", encoding="utf-8"):
            c = json.loads(line)
            self.by_id[c["chunk_id"]] = c
            for n in c["node_ids"]:
                self.by_node.setdefault(n, c)   # 가이드처럼 조각이 여럿이면 첫 조각 (나머지는 벡터 입구로 들어옴)
        cache = BUILD / "emb_cache" / "qwen3-embedding-0.6b"
        hashes = json.load(open(cache / "hashes.json", encoding="utf-8"))
        V = np.load(cache / "vectors.npy")
        row = {h: i for i, h in enumerate(hashes)}
        ids = [cid for cid, c in self.by_id.items()
               if c["kind"] in ENTRY_KINDS and c.get("embed", True) and c["hash"] in row]
        self.vec_ids = ids
        self.V = V[[row[self.by_id[c]["hash"]] for c in ids]]
        self.all_V, self.row = V, row   # 이웃 순위(k_e)용: 임베딩된 모든 청크
        print(f"청크 {len(self.by_id):,}, 입구 벡터 {len(ids):,}")

    def chunk_sim(self, cid, qv):
        c = self.by_id.get(cid)
        if c and c.get("embed", True) and c["hash"] in self.row:
            return float(self.all_V[self.row[c["hash"]]] @ qv)
        return -1.0

    def node_vec(self, nid):
        c = self.by_node.get(nid)
        if c and c.get("embed", True) and c["hash"] in self.row:
            return self.all_V[self.row[c["hash"]]]
        return None

    def _search_chroma(self, qv, namespaces, k, theta, shared):
        if not hasattr(self, "_col"):
            from pipeline.chroma_load import collection
            self._col = collection()
        conds = []
        if namespaces:
            ns = sorted(set(namespaces) | ({"minecraft"} if shared else set()))
            c = {"ns": {"$in": ns}}
            conds.append({"$or": [c, {"kind": {"$in": ["Quest", "Chapter"]}}, {"packguide": True}]} if shared else c)
        if VEC_KINDS != "all":
            conds.append({"kind": {"$in": list(VEC_KINDS)}})
        where = conds[0] if len(conds) == 1 else ({"$and": conds} if conds else None)
        res = self._col.query(query_embeddings=[qv.tolist()], n_results=k, where=where, include=["distances"])
        hits = [(cid, round(1 - d, 3)) for cid, d in zip(res["ids"][0], res["distances"][0])]
        nodes = list(dict.fromkeys(n for cid, sc in hits if sc >= theta for n in self.by_id[cid]["node_ids"]))
        return hits, nodes

    # ---- 단어 일치 입구 (BM25, 2026-10-23 사용자 제안으로 시험). 벡터 입구와 같은 청크, 같은 텍스트
    def bm25(self, q, k):
        if not hasattr(self, "_bm"):
            from sklearn.feature_extraction.text import CountVectorizer
            t = time.time()
            self._cv = CountVectorizer(tokenizer=tokens, lowercase=False, token_pattern=None, dtype=np.float32)
            tf = self._cv.fit_transform(self.by_id[c]["text"] for c in self.vec_ids).tocsc()
            n, dl = tf.shape[0], np.asarray(tf.sum(axis=1)).ravel()
            df = np.diff(tf.indptr)
            idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
            k1, b = 1.2, 0.75
            tf = tf.tocoo()
            w = tf.data * (k1 + 1) / (tf.data + k1 * (1 - b + b * dl[tf.row] / dl.mean())) * idf[tf.col]
            from scipy.sparse import csc_matrix
            self._bm = csc_matrix((w, (tf.row, tf.col)), shape=tf.shape)
            print(f"BM25 색인 {time.time() - t:.1f}초", flush=True)
        qv = self._cv.transform([q])
        sc = np.asarray((self._bm @ qv.T).todense()).ravel()
        if BM25_KINDS != "all":
            if not hasattr(self, "kinds"):
                self.kinds = np.array([self.by_id[c]["kind"] for c in self.vec_ids])
            sc = np.where(np.isin(self.kinds, BM25_KINDS), sc, 0)
        order = np.argsort(-sc)[:k]
        hits = [(self.vec_ids[i], round(float(sc[i]), 2)) for i in order if sc[i] > 0]
        return hits, list(dict.fromkeys(n for cid, _ in hits for n in self.by_id[cid]["node_ids"]))

    def search(self, model, q, namespaces=None, k=None, theta=None, shared=False):
        """질문 벡터 입구. Chroma 컬렉션 graph_entry 에서 찾는다 (VECTOR_STORE=chroma, 2026-10-23 사용자 결정).
        shared=True: namespaces 밖이어도 바닐라(minecraft)·퀘스트·챕터·팩 가이드(kubejs)는 허용"""
        k, theta = k or K_FIND, THETA_FIND if theta is None else theta
        qv = model.encode([q], normalize_embeddings=True, prompt_name="query")[0]
        if VECTOR_STORE == "chroma":
            return self._search_chroma(qv, namespaces, k, theta, shared)
        s = self.V @ qv
        if namespaces and shared:
            if not hasattr(self, "ns"):
                self.ns = np.array([ns_of(cid) for cid in self.vec_ids])
            if not hasattr(self, "kinds"):
                self.kinds = np.array([self.by_id[c]["kind"] for c in self.vec_ids])
            if not hasattr(self, "packguide"):
                self.packguide = np.array([short(c).startswith("guide:kubejs") for c in self.vec_ids])
            ok = (np.isin(self.ns, list(namespaces) + ["minecraft"]) | np.isin(self.kinds, ["Quest", "Chapter"])
                  | self.packguide)
            s = np.where(ok, s, -1)
            namespaces = None
        if VEC_KINDS != "all":
            if not hasattr(self, "kinds"):
                self.kinds = np.array([self.by_id[c]["kind"] for c in self.vec_ids])
            s = np.where(np.isin(self.kinds, VEC_KINDS), s, -1)
        if namespaces:
            if not hasattr(self, "ns"):
                self.ns = np.array([ns_of(cid) for cid in self.vec_ids])
            s = np.where(np.isin(self.ns, list(namespaces)), s, -1)
        order = np.argsort(-s)[:k]
        hits = [(self.vec_ids[i], round(float(s[i]), 3)) for i in order if s[i] > -1]
        nodes = list(dict.fromkeys(n for cid, sc in hits if sc >= theta for n in self.by_id[cid]["node_ids"]))
        return hits, nodes


def qv_of(model, q):
    return model.encode([q], normalize_embeddings=True, prompt_name="query")[0]


def feedback(hits, chunks, qv, log):
    pivots = [n for cid, _ in hits for n in chunks.by_id[cid]["node_ids"]
              if short(n).startswith("item:")][:FB_PIVOTS]
    if not pivots:
        return []
    rows = run("UNWIND $ids AS id MATCH (p:Node {node_id: id})-[r]-(f:Node) WHERE type(r) IN $rels "
               "MATCH (f)-[r2]-(o:Node) WHERE type(r2) = type(r) AND o <> p AND o:Item "
               "AND (startNode(r) = p) = (startNode(r2) = o) "
               "RETURN p.node_id AS p, type(r) AS rel, f.node_id AS f, count(DISTINCT o) AS n, "
               "collect(DISTINCT o.node_id)[..$fetch] AS os", ids=pivots, rels=FB_RELS, fetch=HUB_FETCH)
    out, notes = [], []
    for r in rows:
        os_ = r["os"]
        if r["n"] > HUB_CAP:
            os_ = sorted(os_, key=lambda t: -(float(chunks.node_vec(t) @ qv) if chunks.node_vec(t) is not None else -1))[:HUB_KEEP]
        out += [o for o in os_ if o not in out]
        notes.append(f"{short(r['p'])} -{r['rel']}- {short(r['f'])} {r['n']}개 -> {len(os_)}개")
    log.append(f"feedback: 다리 {[short(p) for p in pivots]}; " + "; ".join(notes[:20]))
    return out


def kind_key(c):
    """같은 종류 판정: 레시피는 레시피 type (덤프 값), 나머지는 청크 종류"""
    if c.get("kind") == "Recipe":
        try:
            return f"Recipe {json.loads(c['text']).get('type')}"
        except (ValueError, KeyError):
            return "Recipe"
    return c.get("kind") or "?"


def merge_same_kind(order, pool, hop_of, log, names=()):
    """merge_from 걸음 이상에서 온 같은 종류 청크가 2개 이상이면, 첫 청크는 그대로 두고 나머지는
    "같은 종류 외 N개: ID (이름)" 한 청크로 합친다 (이름은 노드 name_en 원본). 입구·가까운 청크는 그대로.
    스위치가 꺼져 있어도 비율은 로그에 남긴다"""
    far = {}
    for k in order:
        c = pool[k]
        hop = min((hop_of.get(n, 0) for n in c["node_ids"]), default=0)
        # 질문에 나온 이름이 ID 에 들어 있는 청크는 합치지 않는다 (조회형에서 내용을 잃지 않게)
        if any(sl and sl in short(n).lower() for n in c["node_ids"] for sl in names):
            continue
        if hop >= EV_MERGE_FROM and c.get("kind") != "code":
            far.setdefault(kind_key(c), []).append(k)
    groups = {key: ks for key, ks in far.items() if len(ks) > 1}
    n_same = sum(len(ks) - 1 for ks in groups.values())
    log.append(f"same-kind: 근거 후보 {len(order)}개 중 {EV_MERGE_FROM}걸음 이상 같은 종류 중복 {n_same}개 "
               f"({', '.join(f'{key} {len(ks)}' for key, ks in sorted(groups.items(), key=lambda x: -len(x[1]))[:8])})")
    if not EV_MERGE or not groups:
        return order
    nodes = [n for ks in groups.values() for k in ks[1:] for n in pool[k]["node_ids"]]
    names = {r["id"]: r["name"] for r in run("UNWIND $ids AS id MATCH (n:Node {node_id: id}) "
                                              "RETURN n.node_id AS id, n.name_en AS name", ids=nodes)}
    drop, out = set(), []
    for key, ks in groups.items():
        rest = ks[1:]
        drop.update(rest)
        ids = [n for k in rest for n in pool[k]["node_ids"]]
        lines = [f"- {short(n)}" + (f" ({names[n]})" if names.get(n) else "") for n in dict.fromkeys(ids)]
        mid = f"merged:{key}"
        pool[mid] = {"chunk_id": mid, "node_ids": list(dict.fromkeys(ids)), "kind": "merged", "merged": True,
                     "text": f"Same kind ({key}) as {short(ks[0])}, {len(rest)} more (content omitted):\n" + "\n".join(lines)}
        groups[key] = (ks[0], mid)
    after = {first: mid for first, mid in groups.values()}
    for k in order:
        if k in drop:
            continue
        out.append(k)
        if k in after:
            out.append(after[k])
    log.append(f"merge: {len(drop)}개 청크를 {len(after)}개 목록으로 합침")
    return out


def config_siblings(reached, hop_of, log, seeds=None):
    """도착한 설정 키마다 같은 파일·같은 구역(마지막 '.' 앞)의 키, 데이터 파일마다 같은 폴더의 파일을 본다.
    SIB_MAX 개 이하면 도착에 더한다"""
    have, added, seen_sec = set(reached), [], set()
    for n in [x for x in reached if short(x).startswith(("config:", "data_file:")) and (seeds is None or x in seeds)]:
        if short(n).startswith("config:"):
            f, _, key = short(n).partition("#")
            sec = key.rsplit(".", 1)[0] + "." if "." in key else ""
            pre, label, sep = f"{PFX}{f}#{sec}", "Config", "."
        else:   # 데이터 파일: 같은 폴더의 파일 (예: model_tiers/ 의 단계별 파일)
            f, sec = short(n).rsplit("/", 1)[0], ""
            pre, label, sep = f"{PFX}{f}/", "PackDataFile", "/"
        if (f, sec) in seen_sec:
            continue
        seen_sec.add((f, sec))
        rows = run(f"MATCH (c:`{label}`) WHERE c.node_id STARTS WITH $p RETURN c.node_id AS id", p=pre)
        sib = [r["id"] for r in rows if sep not in r["id"][len(pre):]]
        if len(sib) > SIB_MAX:
            continue
        for x in sib:
            if x not in have:
                have.add(x)
                added.append(x)
                hop_of[x] = hop_of.get(n, 0) + 1
    if added:
        log.append(f"config siblings: {len(added)}개 {[short(x) for x in added][:10]}")
    return list(reached) + added


def code_chunks(ids):
    """Class(소스 있는 것)·Method 노드의 원문 -> 근거 청크 모양"""
    rows = run("MATCH (n:Node) WHERE n.node_id IN $ids AND n.source IS NOT NULL "
               "RETURN n.node_id AS id, n.source AS src, n.src_file AS f, n.src_start_line AS lo", ids=ids)
    return {r["id"]: {"chunk_id": r["id"], "node_ids": [r["id"]], "kind": "code",
                      "text": f"// {r['f']}:{r['lo']}\n{r['src']}"} for r in rows}


# ------------------------------------------------------------------ 따라가기 (끔·상위 k·누적 p 공통)
# 관계 의미 끔: FOLLOW 관계 전부. 켬: 간선 의미 시트(data/edge_semantics/edge_semantics_v2_draft.csv, draft + user_written)
# 의 (출발 라벨, 관계, 방향) 의미 문장과 질문 유사도로 걸음마다 관계를 고른다 (설계 ③). 규칙 1(fields.*)은 제외.
# 허브 규칙 (retrieval_config.yaml hub): 한 노드에서 한 관계로 나가는 이웃이 HUB_CAP 개를 넘으면 질문과 가까운 HUB_KEEP 개만.
# 방향 규칙 (끔일 때): 칸 목록은 들어온 반대쪽으로만, 클래스 관계는 정방향만 (같은 칸·같은 클래스의 다른 것으로 새지 않게)
EDGE_SCORE = "--edge-score" in sys.argv or "--edge-pick" in sys.argv
#   theta  : 유사도 >= THETA_EDGE (설계 그대로. Qwen3 에서는 최고 0.39 라 거의 다 잘림)
#   topk:K : 걸음마다, 지금 갈 수 있는 관계 중 유사도 상위 K 개
#   topp:P : 걸음마다, 유사도를 softmax(온도 TOPP_T)로 바꿔 높은 것부터 누적 P 가 될 때까지
EDGE_PICK = sys.argv[sys.argv.index("--edge-pick") + 1] if "--edge-pick" in sys.argv else CFG["edge"]["pick"]
THETA_EDGE, TOPP_T = CFG["edge"]["theta_edge"], CFG["edge"]["topp_t"]
EDGE_SHEET = Path(PACK["extracted_dir"]).parent / "edge_semantics" / "edge_semantics_v2_draft.csv"
_EDGES = None


def edge_table(model):
    """(출발 라벨, 관계, 방향) -> (의미 벡터, status, 의미 문장)"""
    global _EDGES
    if _EDGES is None:
        import csv
        rows = [r for r in csv.DictReader(open(EDGE_SHEET, encoding="utf-8-sig"))
                if r["meaning"].strip() and not r["relation"].startswith("fields.")]
        V = model.encode([r["meaning"] for r in rows], normalize_embeddings=True, convert_to_numpy=True)
        _EDGES = {(r["start_label"], r["relation"], r["direction"]): (v, r["status"], r["meaning"])
                  for r, v in zip(rows, V)}
    return _EDGES


def _edge(labels, rel, out, E):
    d = "outgoing" if out else "incoming"
    for l in labels:
        if (l, rel, d) in E:
            return E[(l, rel, d)]
    return None


def pick_edges(scores):
    """{관계: 유사도} -> 따라갈 관계만 (EDGE_PICK 방식)"""
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    kind, _, v = EDGE_PICK.partition(":")
    if kind == "topk":
        return dict(ranked[:int(v)])
    if kind == "topp":
        if not ranked:
            return {}
        w = np.exp((np.array([sc for _, sc in ranked]) - ranked[0][1]) / TOPP_T)
        cum = np.cumsum(w / w.sum())
        return dict(ranked[:int(np.searchsorted(cum, float(v))) + 1])
    return {h: sc for h, sc in ranked if sc >= THETA_EDGE}


def walk(start, frontier, namespaces, qv, chunks, log):
    """start: 도착으로 칠 입구 전부, frontier: 따라가기를 시작할 노드. -> (도착 순서, 경로)"""
    E = edge_table(_MODEL) if EDGE_SCORE else None
    types = sorted({k[1] for k in E} | {"ingredients"}) if EDGE_SCORE else FOLLOW + ["ingredients"]
    seen, order, paths, used = set(start), list(dict.fromkeys(start)), [], {}
    hubs, frontier = [], list(dict.fromkeys(frontier))
    hop_of = {n: 0 for n in start}
    how_of, via_of, terminal = {}, {}, set()

    def closeness(t):
        v = chunks.node_vec(t)
        return float(v @ qv) if v is not None else -1.0

    for hop in range(1, (H_EDGE if EDGE_SCORE else MAX_HOPS) + 1):
        if not frontier or len(seen) >= MAX_NODES:
            break
        t_h = time.time()
        hop_types, slot_rels, keep = types, SLOT_RELS, None
        if EDGE_SCORE:
            # 1단계: 지금 갈 수 있는 관계 종류만 (이웃을 펼치지 않아 싸다) -> 의미 점수로 고른다
            kinds = run("UNWIND $ids AS id MATCH (a:Node {node_id: id})-[r]-(b:Node) WHERE type(r) IN $types "
                        "RETURN DISTINCT [l IN labels(a) WHERE l <> 'Node'] AS la, type(r) AS rel, "
                        "startNode(r) = a AS out, b:JeiSlotList AS slot", ids=frontier, types=types)
            cand = {}
            for k in kinds:
                if k["slot"]:   # 칸 목록 너머 관계: ingredients 로 왔으면 레시피 쪽 넷, 아니면 ingredients
                    for rel2 in ([x for x in SLOT_RELS if x != "ingredients"] if k["rel"] == "ingredients"
                                 else ["ingredients"]):
                        e = _edge(["JeiSlotList"], rel2, k["rel"] != "ingredients", E)
                        if e is not None:
                            cand[f"-{k['rel']}-[slots]-{rel2}-"] = (k["rel"], rel2, e)
                else:
                    e = _edge(k["la"], k["rel"], k["out"], E)
                    if e is not None:
                        cand[f"-{k['rel']}-" if k["out"] else f"<-{k['rel']}-"] = (k["rel"], None, e)
            for how, (_, _, e) in cand.items():
                used[how] = (round(float(e[0] @ qv), 3), e[1])
            keep = pick_edges({h: used[h][0] for h in cand})
            log.append(f"edges[{hop}] {EDGE_PICK}: {[(h, round(sc, 3)) for h, sc in keep.items()]}")
            hop_types = sorted({cand[h][0] for h in keep})
            slot_rels = sorted({cand[h][1] for h in keep if cand[h][1]}) or ["-"]
        def per_node(cy, **kw):
            """출발 노드마다 따로 묻고 합친다 (여러 개를 한 번에 물으면 DB 가 나쁜 계획을 골라 수십 초 걸림, H7)"""
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(8) as ex:
                parts = list(ex.map(lambda i: run(cy, ids=[i], **kw), frontier))
            return [r for p in parts for r in p]

        # 칸 목록이 HUB_CAP 개를 넘는 (노드, 관계) 는 DB 가 다 펼치기 전에 따로 뺀다 (흔한 재료: 선인장 등)
        fwd_only = [] if EDGE_SCORE else FORWARD_ONLY
        big = [r for r in per_node("UNWIND $ids AS id MATCH (a:Node {node_id: id})-[r]-(b:JeiSlotList) WHERE type(r) IN $types "
                              "WITH a, type(r) AS rel, count(b) AS nb WHERE nb > $cap "
                              "RETURN a.node_id AS a, rel, nb", types=hop_types, cap=HUB_CAP)]
        # 2단계: (출발 노드, 관계, 방향) 묶음마다 이웃 수와 이웃 목록 (최대 HUB_FETCH) -> 허브 판정은 묶음 단위
        rows = per_node("UNWIND $ids AS id MATCH (a:Node {node_id: id})-[r]-(b:Node) WHERE type(r) IN $types "
                   "AND NOT (type(r) IN $fwd_only AND startNode(r) <> a) "
                   "AND NOT (b:JeiSlotList AND a.node_id + '|' + type(r) IN $big) "
                   "AND NOT (b:JeiSlotList AND COUNT { (b)--() } > $fetch) "
                   "OPTIONAL MATCH (b:JeiSlotList)-[r2]-(c:Node) WHERE type(r2) IN $slot AND c <> a "
                   "AND (type(r) = 'ingredients') <> (type(r2) = 'ingredients') "
                   "WITH a, type(r) AS rel, startNode(r) = a AS out, b:JeiSlotList AS slot, type(r2) AS rel2, "
                   "startNode(r2) = b AS out2, CASE WHEN b:JeiSlotList THEN c.node_id ELSE b.node_id END AS t "
                   "WHERE t IS NOT NULL "
                   "RETURN a.node_id AS a, [l IN labels(a) WHERE l <> 'Node'] AS la, rel, out, slot, rel2, out2, "
                   "count(DISTINCT t) AS n, collect(DISTINCT t)[..$fetch] AS ts",
                   types=hop_types, slot=slot_rels, fetch=HUB_FETCH, fwd_only=fwd_only,
                   big=[f"{b['a']}|{b['rel']}" for b in big])
        for b in big:   # 칸 목록 허브: 칸 목록 HUB_FETCH 개까지만 펼쳐서 후보를 모은다 (n 은 칸 목록 수)
            for r in run("MATCH (a:Node {node_id: $a})-[r]-(b:JeiSlotList) WHERE type(r) = $rel "
                         "WITH a, r, b LIMIT $fetch "
                         "MATCH (b)-[r2]-(c:Node) WHERE type(r2) IN $slot AND c <> a "
                         "AND ($rel = 'ingredients') <> (type(r2) = 'ingredients') "
                         "RETURN startNode(r) = a AS out, type(r2) AS rel2, startNode(r2) = b AS out2, "
                         "collect(DISTINCT c.node_id)[..$fetch] AS ts",
                         a=b["a"], rel=b["rel"], slot=slot_rels, fetch=HUB_FETCH):
                rows.append({"a": b["a"], "rel": b["rel"], "out": r["out"], "slot": True, "rel2": r["rel2"],
                             "out2": r["out2"], "n": max(b["nb"], len(r["ts"])), "ts": r["ts"]})
        giant = per_node("UNWIND $ids AS id MATCH (a:Node {node_id: id})-[r]-(b:JeiSlotList) WHERE type(r) IN $types "
                         "WITH a, type(r) AS rel, b, COUNT { (b)--() } AS d WHERE d > $fetch "
                         "RETURN a.node_id AS a, rel, count(b) AS nb, max(d) AS d", types=hop_types, fetch=HUB_FETCH)
        for g in giant:   # 펼치지 않은 칸 목록 (예: 레시피 17만 개가 같이 쓰는 칸)
            hubs.append(f"[{hop}] {short(g['a'])} -{g['rel']}-[slots] 칸 목록 {g['nb']}개가 각각 연결 {g['d']}개 -> 건너뜀")
        t_db = time.time() - t_h
        groups = []
        for r in rows:
            if r["slot"]:
                how = f"-{r['rel']}-[slots]-{r['rel2']}-"
            else:
                how = f"-{r['rel']}-" if r["out"] else f"<-{r['rel']}-"
            if keep is None or how in keep:
                groups.append((r["a"], how, r["n"], r["ts"], any((l, how) in TERMINAL for l in (r.get("la") or []))))
        nxt = []
        for a, how, n, ts, term in groups:
            ts = [t for t in ts if t not in seen]
            if n > HUB_CAP:   # 허브 규칙
                ts = sorted(ts, key=lambda t: -closeness(t))[:HUB_KEEP]
                hubs.append(f"[{hop}] {short(a)} {how} {n}개 -> {len(ts)}개" + (" (일부만 봄)" if n > HUB_FETCH else ""))
            for t in ts:
                if len(seen) >= MAX_NODES:
                    break
                seen.add(t)
                order.append(t)
                hop_of[t] = hop
                how_of[t] = how
                via_of[t] = (a, n)   # 어디서 왔나, 그 (노드, 관계) 묶음의 이웃 수 (다리 크기)
                if term:   # 참조만 하는 간선: 도착으로만 (근거·다음 걸음에서 뺌)
                    terminal.add(t)
                paths.append(f"[{hop}] {short(a)} {how} {short(t)}")
                # 모드를 고른 질문이면 그 모드 밖 노드는 도착만 하고 넘어가지 않는다 (클래스·메서드는 이어 간다)
                if term:
                    continue
                if not namespaces or ns_of(t) in namespaces or short(t).startswith(("class:", "method:")):
                    nxt.append(t)
        log.append(f"walk[{hop}]: 출발 {len(frontier)}개, 묶음 {len(groups)}, 새 노드 {len(nxt)}, "
                   f"허브 {sum(h.startswith(f'[{hop}]') for h in hubs)}, DB {t_db:.1f}초")
        frontier = nxt
    if hubs:
        log.append(f"hub(>{HUB_CAP} -> {HUB_KEEP}): " + "; ".join(hubs[:30]))
    if EDGE_SCORE:
        log.append("edges: " + ", ".join(f"{h} {sc}{'' if st == 'user_written' else '(d)'}" for h, (sc, st) in
                                         sorted(used.items(), key=lambda x: -x[1][0])[:15]))
    walk.hop_of, walk.how_of, walk.via_of, walk.terminal = hop_of, how_of, via_of, terminal
    return order, paths


_MODEL = None


# ------------------------------------------------------------------ 코드 도구
def class_chain(cid):
    return run("MATCH p = (c:Node {node_id: $id})-[:superclass|`interfaces[]`*0..10]->(x:Class) "
               "WITH x, min(length(p)) AS d RETURN x.node_id AS id, d, x.src_file AS file, "
               "x.src_start_line AS lo, x.src_end_line AS hi ORDER BY d, id", id=cid)


def method_at(file, line):
    rows = run("MATCH (m:Method) WHERE m.src_file = $f AND m.src_start_line <= $l AND m.src_end_line >= $l "
               "RETURN m.node_id AS id ORDER BY m.src_end_line - m.src_start_line LIMIT 1", f=file, l=line)
    return rows[0]["id"] if rows else None


def window(file, line, n=25):
    if not (SOURCES / file).exists():
        return f"// {file}: 소스 파일이 없음 (경로가 바뀜)"
    lines = (SOURCES / file).read_text(encoding="utf-8", errors="replace").split("\n")
    lo = max(0, line - n)
    return f"// {file}:{lo + 1}\n" + "\n".join(lines[lo:line + n])


def find_definition(name, in_class=None):
    if not re.fullmatch(r"[A-Za-z_$][\w$]*", name):
        return {"name": name, "matches": [], "error": "식별자가 아님"}, {}
    pats = qa_min._decl_patterns(name)
    found, scope = [], "none"
    cid = None
    if in_class:
        base = in_class.removeprefix("class:").split("@", 1)[0]   # LLM 이 @<mod_key> 를 붙여 넘기는 경우
        r = run("MATCH (c:Class) WHERE c.node_id STARTS WITH $p OR c.name = $n RETURN c.node_id AS id "
                "ORDER BY c.src_file IS NULL LIMIT 1", p=f"class:{base}@", n=base)
        cid = r[0]["id"] if r else None
    if cid:
        for c in class_chain(cid):
            if not c["file"] or not (SOURCES / c["file"]).exists():   # DB 의 경로가 옛 소스 폴더면 건너뜀
                continue
            hits = [(c["file"], ln) for ln, t in enumerate(
                (SOURCES / c["file"]).read_text(encoding="utf-8", errors="replace").split("\n"), 1)
                if c["lo"] <= ln <= c["hi"] and name in t and any(p.search(t) for p in pats)
                and not t.strip().startswith(("//", "*", "return"))]
            if hits:
                found, scope = hits, f"class_chain:{short(c['id'])} (distance {c['d']})"
                break
    if not found and cid:
        # 클래스 사슬에 없으면 그 클래스가 속한 소스 저장소 전체
        r = run("MATCH (c:Node {node_id: $id}) RETURN c.src_file AS f", id=cid)
        if r and r[0]["f"]:
            root = SOURCES / "/".join(r[0]["f"].split("/")[:2])
            for p in root.rglob("*.java"):
                rel = str(p.relative_to(SOURCES)).replace("\\", "/")
                for ln, t in enumerate(p.read_text(encoding="utf-8", errors="replace").split("\n"), 1):
                    # 이름이 든 줄만 정규식 검사 (긴 줄에서 선언 정규식이 오래 걸려 질문 하나가 20분 멈춘 적 있음)
                    if name in t and len(t) < 400 and any(pt.search(t) for pt in pats)                             and not t.strip().startswith(("//", "*", "return")):
                        found.append((rel, ln))
            scope = f"repo:{root.name}"
    added = {}
    for f, ln in found[:5]:
        mid = method_at(f, ln)
        if mid:
            added.update(code_chunks([mid]))
        else:
            added[f"code:{f}:{ln}"] = {"chunk_id": f"code:{f}:{ln}", "node_ids": [], "kind": "code",
                                       "text": window(f, ln)}
    return {"name": name, "in_class": in_class, "scope": scope, "total": len(found),
            "matches": [{"file": f, "line": ln} for f, ln in found[:5]]}, added


_MEMBER = re.compile(r"^\s*(?:(?:public|protected|private|static|final|abstract|synchronized|default)\s+)+"
                     r"[\w<>\[\],.? ]+?\s+(\w+)\s*(\(|=|;)")


def class_members(cids, limit=5):
    """근거에 있는 클래스와 그 상위 클래스의 필드·메서드 이름 (소스 원문에서 선언 줄만 정규식으로)"""
    out, done = [], set()
    for cid in cids:
        for c in class_chain(cid):
            if c["id"] in done or not c["file"] or len(done) >= limit or not (SOURCES / c["file"]).exists():
                continue
            done.add(c["id"])
            lines = (SOURCES / c["file"]).read_text(encoding="utf-8", errors="replace").split("\n")[c["lo"] - 1:c["hi"]]
            fields, methods = [], []
            for t in lines:
                m = _MEMBER.match(t)
                if m and len(t) < 300:
                    (methods if m.group(2) == "(" else fields).append(m.group(1))
            out.append(f"{short(c['id'])}: fields {sorted(set(fields))[:60]}; methods {sorted(set(methods))[:60]}")
    return out


def explore_code(llm, question, collected, log):
    code = {k: v for k, v in collected.items() if v.get("kind") == "code"}
    if not code:
        log.append("code: 코드 근거 없음, 도구 호출 안 함")
        return
    members = class_members([k for k in code if short(k).startswith("class:")])
    log.append(f"code members: {len(members)}개 클래스")
    msgs = [{"role": "system", "content":
             "You are looking at Java source chunks from Minecraft mods. If answering the question needs a "
             "definition that is referenced but not shown (a superclass, a constant, a method), call "
             "find_definition with that exact name and the class id (the chunk id starting with 'class:') where "
             "it is used. If several names are needed, request them all in the same turn (parallel calls). "
             "Call tools only when needed. Reply 'done' when nothing else is needed."},
            {"role": "user", "content": f"Question: {question}\n\nCode chunks:\n{qa_min.fmt(code)}\n\n"
                                        "Declared members of these classes and their superclasses (use these exact "
                                        "names with find_definition; do not guess names):\n" + "\n".join(members)}]
    tool = json.loads(json.dumps(qa_min.TOOL))
    from concurrent.futures import ThreadPoolExecutor
    for _ in range(qa_min.MAX_TOOL_CALLS):
        # gpt-6-luna 는 chat/completions 에서 함수 도구를 쓰려면 reasoning_effort 가 none 이어야 한다 (GMS 400 오류)
        resp = llm.chat.completions.create(model=qa_min.MODEL, messages=msgs, tools=[tool],
                                           parallel_tool_calls=True, reasoning_effort="none")
        m = resp.choices[0].message
        if not m.tool_calls:
            log.append(f"code: LLM 종료 ({(m.content or '').strip()[:80]})")
            return
        msgs.append(m.model_dump(exclude_none=True))
        # 한 응답의 도구 요청을 모두 같이 실행한다 (LLM 호출 횟수를 줄이려고, 2026-10-23 사용자 승인)
        calls = [(tc, json.loads(tc.function.arguments)) for tc in m.tool_calls]
        if SERIAL_TOOLS:   # 비교용: 예전처럼 한 번에 하나만
            for tc, _ in calls[1:]:
                msgs.append({"role": "tool", "tool_call_id": tc.id, "content": "skipped: one call per turn"})
            calls = calls[:1]
        with ThreadPoolExecutor(min(8, len(calls))) as ex:
            results = list(ex.map(lambda c: find_definition(c[1].get("name", ""), c[1].get("in_class")), calls))
        for (tc, args), (res, added) in zip(calls, results):
            log.append(f"tool: find_definition({args}) scope={res.get('scope')} total={res.get('total')} -> {list(added)}")
            collected.update({k: v for k, v in added.items() if k not in collected})
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(
                {**res, "chunks": {k: v["text"] for k, v in added.items()}}, ensure_ascii=False)[:20000]})
    log.append(f"code: 최대 {qa_min.MAX_TOOL_CALLS}회 도달")


# ------------------------------------------------------------------ 답변
def source_status(collected):
    """근거에 나온 모드마다 소스 상태 (라이선스 표 + 받은 소스). 표의 값을 옮길 뿐 지어내지 않는다"""
    import csv
    lic = {r["modId"]: r for r in csv.DictReader(open(Path(PACK["extracted_dir"]).parent.parent / "docs" /
                                                      "mod_sources.csv", encoding="utf-8-sig"))}
    fetched = {p.parent.parent.name for p in SOURCES.glob("*/*/.fetched.json")}
    out = {}
    for c in collected.values():
        for n in c["node_ids"]:
            ns = ns_of(n)
            if ns in out or short(n).startswith(("class:", "method:")):
                continue
            row = lic.get(ns)
            if ns in fetched:
                out[ns] = "source code available"
            elif row is None or ns == "minecraft":
                out[ns] = "no mod source code (vanilla or not a code mod)"
            elif row["판정"] not in {"사용 가능", "사용 가능(조건)", "개인용만"}:
                out[ns] = f"source code not usable for license reasons ({row['판정']})"
            else:
                out[ns] = "source code usable but not collected yet"
    return out


# ------------------------------------------------------------------ 목록형 (설계 ④-B)
LIST_MAX = 2000          # 한 관계 묶음에서 나열할 최대 개수
THETA_KEY = 0.5          # 필터 field 와 항목 JSON 키 경로의 임베딩 유사도 하한
OPS = {"==": lambda a, b: a == b, "!=": lambda a, b: a != b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
       "<": lambda a, b: a < b, "<=": lambda a, b: a <= b, "contains": lambda a, b: str(b).lower() in str(a).lower()}


def list_path(start, filters, model, log):
    """입구에서 1걸음 이웃을 관계별로 묶어 LLM 없이 나열한다. 칸 목록은 걸음에 넣지 않는다.
    어느 관계를 고를지(관계 의미 유사도 θ_edge)는 간선 의미 문장이 v2 이름으로 정해진 뒤에 붙인다 -> 지금은 전부"""
    rows = run("UNWIND $ids AS id MATCH (a:Node {node_id: id})-[r]-(b:Node) WHERE type(r) IN $types "
               "AND NOT (type(r) IN $fwd_only AND startNode(r) <> a) "
               "OPTIONAL MATCH (b:JeiSlotList)-[r2]-(c:Node) WHERE type(r2) IN $slot AND c <> a "
               "AND (type(r) = 'ingredients') <> (type(r2) = 'ingredients') "
               "WITH a, r, b, r2, CASE WHEN b:JeiSlotList THEN c ELSE b END AS t WHERE t IS NOT NULL "
               "RETURN a.node_id AS a, type(r) AS rel, startNode(r) = a AS out, type(r2) AS rel2, "
               "t.node_id AS t, t.name_en AS name, [l IN labels(t) WHERE l <> 'Node'] AS labels",
               ids=start, types=FOLLOW + ["ingredients"], slot=SLOT_RELS, fwd_only=FORWARD_ONLY)
    groups = {}
    for r in rows:
        if r["rel2"]:   # 칸 목록을 지난 경우: 레시피 쪽에서 본 칸 역할 (input/output/catalyst) 로 묶는다
            key = f"{r['rel2']} (recipe slot)" if r["rel"] == "ingredients" else f"recipe {r['rel']} -> {r['rel2']}"
        else:
            key = f"-{r['rel']}->" if r["out"] else f"<-{r['rel']}-"
        g = groups.setdefault(key, {})
        g.setdefault(r["t"], {"id": short(r["t"]), "name": r["name"], "labels": r["labels"], "from": short(r["a"])})
    log.append("list: " + ", ".join(f"{k} {len(v)}" for k, v in groups.items()))
    if filters:
        groups = {k: apply_filters(v, filters, model, log) for k, v in groups.items()}
    return {k: list(v.values())[:LIST_MAX] for k, v in groups.items() if v}


def _flatten(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _flatten(v, f"{path}.{k}" if path else k)
    elif isinstance(obj, list):
        for v in obj:
            yield from _flatten(v, path + "[]")
    else:
        yield path, obj


def apply_filters(items, filters, model, log):
    """조건 field 를 항목 JSON 키 경로와 임베딩으로 맞추고(키 이름이 모드마다 달라서), 값 비교는 코드로"""
    from pipeline.graph_v2 import _unjson
    ids = [PFX + v["id"] if not v["id"].startswith(("class:", "method:", "guide:", "jar_json:")) else v["id"]
           for v in items.values()]
    props = {r["id"]: r["p"] for r in run("MATCH (n:Node) WHERE n.node_id IN $ids RETURN n.node_id AS id, "
                                          "properties(n) AS p", ids=ids)}
    flat = {nid: [(k, v) for key, val in p.items() for k, v in _flatten(_unjson(val), key)]
            for nid, p in props.items()}
    keys = sorted({k for kv in flat.values() for k, _ in kv})
    if not keys:
        return {}
    K = model.encode(keys, normalize_embeddings=True, convert_to_numpy=True)
    out = dict(items)
    for f in filters:
        fv = model.encode([f["field"]], normalize_embeddings=True, convert_to_numpy=True)[0]
        sim = K @ fv
        best = {keys[i]: float(sim[i]) for i in np.argsort(-sim)[:20] if sim[i] >= THETA_KEY}
        log.append(f"filter {f}: 키 후보 {list(best.items())[:5]}")
        keep = {}
        for nid, v in out.items():
            vals = [val for k, val in flat.get(PFX + v["id"], flat.get(v["id"], [])) if k in best]
            try:
                if any(OPS[f["op"]](val, f["value"]) for val in vals
                       if isinstance(val, (int, float)) == isinstance(f["value"], (int, float))):
                    keep[nid] = v
            except TypeError:
                continue
        out = keep
    return out


# ------------------------------------------------------------------ 목록형: LLM 이 필터 도구를 쓴다 (2026-10-23 사용자 결정)
# 질문 준비가 필터를 미리 만들지 않고, 답변 LLM 이 후보 묶음의 실제 필드 이름을 보고 filter 도구를 부른다. 비교는 코드가 한다.
LIST_TOOL = CFG.get("list", {}).get("filter_tool", False)


def recipe_results(groups, log):
    """입구가 재료(input)인 레시피들의 결과물 아이템 묶음을 더한다 (예: 감자로 만드는 음식)"""
    recipes = [PFX + it["id"] for it in groups.get("input (recipe slot)", {}).values()]
    if not recipes:
        return groups
    rows = run("UNWIND $ids AS id MATCH (r:Recipe {node_id: id})-[:output]->(:JeiSlotList)-[:ingredients]->(t:Node) "
               "RETURN DISTINCT t.node_id AS t, t.name_en AS name, r.node_id AS r", ids=recipes)
    g = groups.setdefault("results of those recipes", {})
    for r in rows:
        g.setdefault(r["t"], {"id": short(r["t"]), "name": r["name"], "labels": [], "from": short(r["r"])})
    log.append(f"list: 그 레시피들의 결과물 {len(g)}개")
    return groups


def _group_fields(items):
    """묶음 항목들의 펼친 필드 -> {id: [(키, 값)]}"""
    from pipeline.graph_v2 import _unjson
    ids = [PFX + v["id"] if not v["id"].startswith(("class:", "method:", "guide:", "jar_json:")) else v["id"]
           for v in items.values()]
    props = {r["id"]: r["p"] for r in run("MATCH (n:Node) WHERE n.node_id IN $ids RETURN n.node_id AS id, "
                                          "properties(n) AS p", ids=ids)}
    return {short(nid): [(k, v) for key, val in p.items() if key not in ("pack_id", "pack_version", "node_id")
                         for k, v in _flatten(_unjson(val), key)] for nid, p in props.items()}


FILTER_TOOL = {"type": "function", "function": {
    "name": "filter_items",
    "description": "Keep the items of one candidate group whose field matches a condition. The comparison is done "
                   "by code on the dump values. Use exact field names from the field list. Returns matching items "
                   "with the field value.",
    "parameters": {"type": "object", "properties": {
        "group": {"type": "string"}, "field": {"type": "string", "description": "exact field path"},
        "op": {"type": "string", "enum": ["==", "!=", ">", ">=", "<", "<=", "contains"]},
        "value": {"description": "number or string"},
        "on_previous": {"type": "boolean", "description": "filter the previous result of this group instead"}},
        "required": ["group", "field", "op", "value"]}}}
LIST_GROUP_TOOL = {"type": "function", "function": {
    "name": "list_group", "description": "Return all items (id, name) of one candidate group.",
    "parameters": {"type": "object", "properties": {"group": {"type": "string"}}, "required": ["group"]}}}


def list_with_tools(llm, question, groups, log):
    fields = {g: _group_fields(items) for g, items in groups.items()}
    desc = []
    for g, items in groups.items():
        cnt = {}
        for kv in fields[g].values():
            for k, v in kv:
                if isinstance(v, (int, float, str)) and k not in cnt:
                    cnt[k] = v
        freq = {}
        for kv in fields[g].values():
            for k in {k for k, _ in kv}:
                freq[k] = freq.get(k, 0) + 1
        top = sorted(freq, key=lambda k: -freq[k])[:60]
        sample = [it["name"] or it["id"] for it in list(items.values())[:15]]
        desc.append(f"## group \"{g}\" ({len(items)} items) e.g. {sample}\nfields (count, example): "
                    + "; ".join(f"{k} ({freq[k]}, {str(cnt.get(k))[:30]})" for k in top))
    msgs = [{"role": "system", "content":
             "Answer a list question about a Minecraft modpack from candidate groups built from the game dump. "
             "Every item in a group is already connected to the thing the question names (the group name says how; "
             "e.g. 'input (recipe slot)' = recipes that use it, 'results of those recipes' = what those recipes make), "
             "so do not re-check that link; filter only on the question's condition. "
             "If the question has a condition, call filter_items with an exact field name from the field list "
             "(each call filters the whole group; set on_previous=true to filter the result of your previous "
             "filter on that group instead). To see a whole group, call list_group. Do not invent items or values: list only items returned by the tools. "
             "Then answer in the question's language with the item names and the values you filtered on."},
            {"role": "user", "content": f"Question: {question}\n\nCandidate groups:\n" + "\n".join(desc)}]
    current = {g: dict(items) for g, items in groups.items()}
    for _ in range(qa_min.MAX_TOOL_CALLS + 1):
        resp = llm.chat.completions.create(model=qa_min.MODEL, messages=msgs, tools=[FILTER_TOOL, LIST_GROUP_TOOL],
                                           reasoning_effort="none")
        m = resp.choices[0].message
        if not m.tool_calls:
            return m.content or "", current
        msgs.append(m.model_dump(exclude_none=True))
        for tc in m.tool_calls:
            a = json.loads(tc.function.arguments)
            g = a.get("group")
            if g not in current:
                out = {"error": f"no group {g}", "groups": list(current)}
            elif tc.function.name == "list_group":
                out = {"items": [[it["id"], it["name"]] for it in current[g].values()][:500]}
            else:
                keep, vals = {}, {}
                base = current[g] if a.get("on_previous") else groups[g]
                for nid, it in base.items():
                    for k, v in fields[g].get(it["id"], []):
                        try:
                            if k == a["field"] and (OPS[a["op"]](v, a["value"]) if a["op"] != "contains"
                                                    else str(a["value"]).lower() in str(v).lower()):
                                keep[nid], vals[it["id"]] = it, v
                                break
                        except TypeError:
                            continue
                current[g] = keep
                out = {"count": len(keep), "items": [[it["id"], it["name"], vals[it["id"]]] for it in keep.values()][:300]}
            log.append(f"list tool: {tc.function.name}({a}) -> {out.get('count', len(out.get('items', [])))}")
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(out, ensure_ascii=False)[:20000]})
    log.append("list tool: 최대 횟수 도달 -> 도구 없이 답만 받음")
    msgs.append({"role": "user", "content": "Now answer using only the tool results above."})
    resp = llm.chat.completions.create(model=qa_min.MODEL, messages=msgs)
    return resp.choices[0].message.content or "", current


def format_list(groups):
    lines = []
    for k, items in groups.items():
        lines.append(f"[{k}] {len(items)}개")
        lines += [f"- {it['name'] or it['id']} ({it['id']})" for it in items[:200]]
        if len(items) > 200:
            lines.append(f"- ... 외 {len(items) - 200}개")
    return "\n".join(lines) or "연결된 항목 없음"


def main():
    args = [a for a in sys.argv[2:] if a not in ("--serial-tools", "--edge-score")]
    # --model 이름: 답변·준비 LLM 을 바꿔 비교 (기본은 .env 의 GMS_MODEL)
    if "--model" in args:
        k = args.index("--model")
        qa_min.MODEL = args[k + 1]
        del args[k:k + 2]
    ui_mod = None   # --mod 이름: 스트림릿 모드 드롭다운을 고른 것과 같다 (범위를 그 모드로 한정)
    if "--mod" in args:
        k = args.index("--mod")
        ui_mod = args[k + 1]
        del args[k:k + 2]
    out_name = f"qa_v2_results_{qa_min.MODEL}{'_serial' if SERIAL_TOOLS else ''}{'_edge' if EDGE_SCORE else ''}.json"
    if args and args[0] == "--file":
        qs = [l.strip() for l in open(args[1], encoding="utf-8") if l.strip() and not l.startswith(("[", "검증"))]
    else:
        qs = args
    chunks, llm, model, N = setup()
    results = []
    for q in qs:
        try:
            results.append(ask(q, chunks, llm, model, N, ui_mod))
        except Exception as e:   # 한 질문 실패가 나머지를 막지 않게
            results.append({"question": q, "error": f"{type(e).__name__}: {e}"})
            print("ERROR", q, e, flush=True)
    out = BUILD / out_name
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", out)


def setup():
    """청크·벡터, LLM(호출 수 기록), 임베딩 모델, 이름 사전을 준비한다"""
    from pipeline.name_resolve import Names
    from pipeline.step4_embed import load_model
    chunks, llm = Chunks(), qa_min.client()
    # LLM 호출 수·시간을 질문마다 기록 (속도 개선 전후 비교용)
    raw_create = llm.chat.completions.create

    def counted(*a, **k):
        t = time.time()
        resp = None
        try:
            resp = raw_create(*a, **k)
            return resp
        finally:
            LLM_STATS["calls"] += 1
            LLM_STATS["seconds"] += time.time() - t
            if resp is not None and resp.usage:
                LLM_STATS["prompt_tokens"] += resp.usage.prompt_tokens
                LLM_STATS["completion_tokens"] += resp.usage.completion_tokens
    llm.chat.completions.create = counted
    model = load_model(EMBED_MODEL, device="cpu")   # 질문 임베딩은 CPU 로 (0.1초, GPU 불필요. 2026-10-23 사용자 결정)
    global _MODEL
    _MODEL = model
    N = Names(model=model)
    # v2 의 Mod 노드 ID 는 팩 접두어가 붙어 있다 -> 모드 사전 키를 접두어 없는 모드 ID 로
    for k in list(N.mods):
        if k.startswith(PFX):
            v = N.mods.pop(k)
            short_k = k[len(PFX) + len("mod:"):]
            N.mods.setdefault(short_k, []).extend(v)
            N.mod_display.setdefault(short_k, N.mod_display.pop(k, short_k))
    extend_names(N)
    qa_min.code_availability = source_status
    raw_resolve_item = N.resolve_item
    norm_index = {}
    for k in N.items:
        norm_index.setdefault(norm_name(k), []).append(k)

    def resolve_item(name, mod_ids=()):
        k = name.strip().lower()
        if not ITEM_CHAR or k in N.items:
            return raw_resolve_item(name, mod_ids)
        from difflib import get_close_matches, SequenceMatcher
        nk, how = norm_name(name), None
        keys = norm_index.get(nk, [])
        if keys:
            how = f"norm:{nk}"
        elif len(nk) >= ITEM_MIN_LEN:
            close = get_close_matches(nk, list(norm_index), n=2, cutoff=ITEM_CHAR)
            # 1등이 하나로 정해질 때만 (같은 점수 2개면 애매하므로 임베딩에 맡김)
            if close and (len(close) == 1 or SequenceMatcher(None, nk, close[0]).ratio()
                          > SequenceMatcher(None, nk, close[1]).ratio()):
                keys = norm_index[close[0]]
                how = f"chars:{close[0]} {SequenceMatcher(None, nk, close[0]).ratio():.2f}"
        if not keys:
            return raw_resolve_item(name, mod_ids)
        from pipeline.name_resolve import namespace
        nss = {m.split("mod:", 1)[-1] for m in mod_ids}
        nodes = sorted({n for key in keys for n in N.items[key] if not nss or namespace(n) in nss})
        if not nodes:
            return raw_resolve_item(name, mod_ids)
        cands = {}
        for n in nodes:
            cands.setdefault(namespace(n), []).append(n)
        return {"name": name, "status": "ok" if len(cands) == 1 else "ambiguous", "nodes": nodes,
                "candidates": cands, "how": how, "matched": N.display[keys[0]]}
    N.resolve_item = resolve_item
    raw_resolve_mod = N.resolve_mod

    def resolve_mod(name):
        r = raw_resolve_mod(name)
        if r["status"] == "ok" or not MOD_CHAR:
            return r
        from difflib import SequenceMatcher
        norm = lambda x: re.sub(r"[^a-z0-9]", "", x.lower())
        q = norm(name)
        scored = sorted(((SequenceMatcher(None, q, norm(k)).ratio(), k) for k in N.mods if norm(k)), reverse=True)
        if scored and scored[0][0] >= MOD_CHAR:
            ids = sorted({m for sc, k in scored if sc == scored[0][0] for m in N.mods[k]})
            return {"name": name, "status": "ok" if len(ids) == 1 else "ambiguous", "mods": ids,
                    "how": f"chars:{scored[0][1]} {scored[0][0]:.2f}", "near": [(k, round(sc, 2)) for sc, k in scored[:5]]}
        r["near_chars"] = [(k, round(sc, 2)) for sc, k in scored[:5]]
        return r
    N.resolve_mod = resolve_mod
    return chunks, llm, model, N


# ------------------------------------------------------------------ 입구 (2026-10-23 사용자 승인)
# 1. 이름 사전: Item·Block 에 더해 몹·효과·인챈트(덤프 lang 값), 퀘스트 제목(원본 lang)
# 2. 못 맞춘 이름은 되묻지 않고 벡터 입구에 맡긴다. 되묻기는 같은 이름이 여러 모드에 있을 때만
# 3. 모드 이름 -> 그 모드 + 그 모드를 required 로 두는 모드 (덤프 mod.json dependencies[].mod)
# 4. 같은 이름 후보가 여럿이면 JEI 에 보이는 것(덤프 jei_ingredients visible)만. 통합으로 숨겨진 것은 뺀다
REGISTRY_NAME_KEYS = {"EntityType": "entity", "MobEffect": "effect", "Enchantment": "enchantment"}


def extend_names(N):
    from pipeline.chunks_v2 import Lang
    from pipeline.doc_chunks import clean
    lang = Lang(PACK["dump_dir"]).entries
    added = 0
    for label, head in REGISTRY_NAME_KEYS.items():
        for r in run(f"MATCH (n:`{label}`) RETURN n.node_id AS id, n.id AS rid"):
            ns, _, path = (r["rid"] or "").partition(":")
            name = lang.get(f"{head}.{ns}.{path}")
            if name:
                N.items.setdefault(name.strip().lower(), []).append(r["id"])
                N.display.setdefault(name.strip().lower(), name.strip())
                added += 1
    for r in run("MATCH (q:Quest) RETURN q.node_id AS id, q.lang AS lang"):
        title = clean((json.loads(r["lang"]) if r["lang"] else {}).get("title") or "")
        if title:
            N.items.setdefault(title.lower(), []).append(r["id"])
            N.display.setdefault(title.lower(), title)
            added += 1
    # JEI 에 보이는 아이템 (통합으로 숨겨진 것 구분)
    global JEI_VISIBLE
    JEI_VISIBLE = set()
    for f in Path(PACK["dump_dir"]).glob("*/jei_ingredients.json"):
        for i in json.load(open(f, encoding="utf-8-sig")):
            if i.get("type") == "item_stack" and i.get("visible") and i.get("id"):
                JEI_VISIBLE.add(i["id"])
    print(f"이름 사전 추가 {added}개, JEI 에 보이는 아이템 {len(JEI_VISIBLE):,}", flush=True)


JEI_VISIBLE = set()


def _rid(nid):
    local = short(nid)
    kind, _, rest = local.partition(":")
    return rest.split("#", 1)[-1] if kind == "registry_entry" else rest


def _visible_first(nodes):
    """같은 이름 후보 중 JEI 에 보이는 아이템·블록만 (하나도 안 보이면 그대로)"""
    items = [n for n in nodes if short(n).startswith(("item:", "block:"))]
    vis = [n for n in items if _rid(n) in JEI_VISIBLE]
    if not vis or len(vis) == len(items):
        return nodes, []
    hidden = [n for n in items if n not in vis]
    return [n for n in nodes if n not in hidden], hidden


def mod_family(mod_ids):
    """모드 + 그 모드를 required 로 두는 모드 (덤프 dependencies[].mod, type=required)"""
    rows = run("MATCH (a:Mod)-[r:`dependencies[].mod`]->(b:Mod) WHERE b.node_id IN $ids AND r.type = 'required' "
               "RETURN a.node_id AS id", ids=list(mod_ids))
    return set(mod_ids) | {r["id"] for r in rows}


def _by_mod(nodes, named, family):
    """모드는 거르지 않고 고르는 데만: 이름 후보가 여러 모드에 있을 때 고른 모드 -> 그 애드온 순으로 좁힌다"""
    for nss in (named, family):
        hit = [n for n in nodes if ns_of(n) in nss]
        if hit:
            return hit
    return nodes


def _tag_fallback(name, log):
    """이름이 맞은 아이템이 JEI 에 하나도 안 보이면 (예: Steel -> xycraft 숨은 아이템)
    태그 c:<종류>/<이름> 의 JEI 에 보이는 아이템. 종류는 ingots -> gems -> 나머지 전부 순"""
    slug = name.strip().lower().replace(" ", "_")
    rows = run("MATCH (t:Tag)-[:`values[]`]->(i:Node) WHERE t.node_id ENDS WITH $suffix "
               "AND t.node_id CONTAINS '|tag:minecraft:item#c:' RETURN t.node_id AS t, i.node_id AS i",
               suffix=f"/{slug}")
    groups = {}
    for r in rows:
        if _rid(r["i"]) in JEI_VISIBLE:
            groups.setdefault(r["t"].rsplit("#c:", 1)[-1].split("/")[0], []).append(r["i"])
    for g in ("ingots", "gems"):
        if g in groups:
            log.append(f"name {name}: JEI 에 안 보임 -> 태그 c:{g}/{slug} {[short(x) for x in groups[g]]}")
            return sorted(set(groups[g]))
    out = sorted({x for v in groups.values() for x in v})
    if out:
        log.append(f"name {name}: JEI 에 안 보임 -> 태그 c:*/{slug} {[short(x) for x in out]}")
    return out


def word_in_mod(name, mods, N):
    """말한 모드 안에서 (없으면 그 애드온까지), 질문 이름의 단어를 모두 온전한 단어로 포함하는
    아이템·블록 이름이 하나뿐이면 그 노드들. mods = [말한 모드, 모드+애드온] 순"""
    words = re.findall(r"[a-z0-9]+", name.lower())
    if not words:
        return []
    for scope in mods:
        hits = {}
        for key, nodes in N.items.items():
            kw = set(re.findall(r"[a-z0-9]+", key))
            if all(w in kw for w in words):
                inside = [x for x in nodes if ns_of(x) in scope and short(x).startswith(("item:", "block:"))]
                if inside:
                    hits[key] = inside
        if hits:
            return next(iter(hits.values())) if len(hits) == 1 else []
    return []


def resolve_v2(prep, N, log, ui_mod=None):
    """모드 규칙 (2026-10-23 사용자 결정)
    A. 드롭다운(ui_mod)으로 모드를 골랐으면 범위를 그 모드(+애드온)로 한정한다. 다른 모드 것을 물은 건 사용자 잘못.
    B. 드롭다운이 없으면 질문 속 모드 이름은 같은 이름이 여럿일 때 고르는 데만 쓴다.
       이름이 하나로 찾아졌는데 말한 모드가 틀렸으면 진행하고 답에서 바로잡는다 (예: 니트로 크리스탈은 Powah).
       모드도 모르고 이름도 못 찾으면 되묻는다.
    -> (이름 시작 노드, 모드 네임스페이스, 되물을 것, 한정 여부, 답에 넣을 정정 문장들)"""
    asks, mod_ids, unknown_mods, notes = [], set(), [], []
    for m in ([ui_mod] if ui_mod else prep["mods"]):
        r = N.resolve_mod(m)
        log.append(f"mod({'dropdown' if ui_mod else 'question'}): {json.dumps(r, ensure_ascii=False)}")
        mod_ids |= set(r["mods"])
        if r["status"] != "ok":
            unknown_mods.append(r)
    if ui_mod and unknown_mods:
        return [], set(), unknown_mods, False, notes
    named = {short(m).removeprefix("mod:") for m in mod_ids}
    if mod_ids:
        fam = mod_family(mod_ids)
        log.append(f"mod family: {sorted(short(m) for m in fam)}")
        mod_ids = fam
    family = {short(m).removeprefix("mod:") for m in mod_ids}
    start, missing = [], []
    for n in prep["names"]:
        # B: 모드로 거르지 않는다 (바닐라 Phantom 처럼 모드 밖 이름도 잡히게). A: 고른 모드 안에서만
        r = N.resolve_item(n, sorted(f"mod:{x}" for x in family) if ui_mod else ())
        nodes = r["nodes"]
        # 퀘스트 제목은 아이템·몹 등 다른 이름이 없을 때만 (제목이 아이템 이름과 겹치는 경우가 많음)
        if any(not short(x).startswith("quest:") for x in nodes):
            nodes = [x for x in nodes if not short(x).startswith("quest:")]
        if family and nodes and not any(ns_of(x) in family for x in nodes) and len({ns_of(x) for x in nodes}) > 1:
            # 말한 모드 안에 그 이름이 없고 다른 여러 모드에만 있으면 되묻지 않고 벡터 입구로
            # (예: "아이언퍼네스의 화로" -> Furnace 는 바닐라·여러 모드에만 있음, Iron Furnaces 의 화로들을 뜻함)
            log.append(f"name {n}: 말한 모드 안에 없고 다른 모드 여럿에만 있음 -> 벡터 입구로")
            nodes = []
            r.update(nodes=[], candidates={}, status="unrecognized")
        nodes = _by_mod(nodes, named, family) if family else nodes
        items = [x for x in nodes if short(x).startswith(("item:", "block:"))]
        if items and len(items) == len(nodes) and not any(_rid(x) in JEI_VISIBLE for x in items):
            nodes = _tag_fallback(n, log) or nodes
        if nodes != r["nodes"]:
            cands = {}
            for x in nodes:
                cands.setdefault(qa_min.node_namespace(short(x)), []).append(x)
            r.update(nodes=nodes, candidates=cands,
                     status="unrecognized" if not nodes else "ok" if len(cands) <= 1 else "ambiguous")
        if r["status"] == "ambiguous" or (r["status"] == "ok" and len(r["nodes"]) > 1):
            nodes, hidden = _visible_first(r["nodes"])
            if hidden:
                log.append(f"name {n}: JEI 에 숨겨진 후보 제외 {[short(h) for h in hidden]}")
                r["nodes"] = nodes
                cands = {}
                for x in nodes:
                    cands.setdefault(qa_min.node_namespace(short(x)), []).append(x)
                r["candidates"] = cands
                r["status"] = "ok" if len(cands) <= 1 else "ambiguous"
        log.append(f"name: {json.dumps({k: r[k] for k in ('name', 'status', 'how') if k in r}, ensure_ascii=False)} "
                   f"-> {[short(x) for x in r['nodes']][:8]}")
        if r["status"] == "ok":
            start += [x for x in r["nodes"] if x not in start]
            # 모드 정정은 모드에 속한 노드(아이템·블록·등록 항목)일 때만 (퀘스트·가이드 제목은 모드가 아님)
            owned = [x for x in r["nodes"] if short(x).startswith(("item:", "block:", "registry_entry:"))]
            outside = sorted({ns_of(x) for x in owned} - family) if (named or unknown_mods) and not ui_mod and owned else []
            if outside and not any(ns_of(x) in family for x in owned):
                said = ", ".join(prep["mods"])
                real = ", ".join(N.mod_display.get(o, o) for o in outside)
                notes.append(f"The user said the mod is '{said}', but '{n}' belongs to the mod '{real}'. "
                             f"Politely correct this at the start of the answer.")
                log.append(f"name {n}: 말한 모드({said})가 아니라 {real} -> 답에서 정정")
        elif r["status"] == "ambiguous":
            asks.append(r)
        elif family and (word := word_in_mod(n, [named, family], N)):
            # 말한 모드 안에서 질문 이름의 단어를 모두 포함한 아이템 이름이 하나뿐이면 그것 (약어: Create 의 fan -> Encased Fan)
            start += [x for x in word if x not in start]
            log.append(f"name {n}: 모드 안 단어 일치 -> {[short(x) for x in word]}")
        else:
            rm = N.resolve_mod(n)   # 이름이 모드 이름이면 모드 노드를 입구로 (예: "Logistic Network" -> Logistics Networks)
            if rm["status"] == "ok":
                start += [x for x in rm["mods"] if x not in start]
                log.append(f"name {n}: 모드 이름 -> {[short(x) for x in rm['mods']]} ({rm['how']})")
                continue
            missing.append(n)
            log.append(f"name {n}: 사전에 없음 -> 되묻지 않고 벡터 입구로")
    if unknown_mods and missing:   # 모드도 모르고 이름도 못 찾음 -> 되묻기 (H2)
        asks += unknown_mods
    return start, family, asks, bool(ui_mod), notes


# ------------------------------------------------------------------ 채점용 (eval_v2.py)
NO_ANSWER = False
# 질문 준비 결과 캐시: 다시 채점할 때 토큰 0. 화면에서 쓸 때는 환경 변수 QA_PREP_CACHE 로 다른 파일 (채점 캐시와 안 섞이게)
PREP_CACHE_PATH = Path(os.environ.get("QA_PREP_CACHE", BUILD.parent / "eval" / "prep_cache.json"))


def cached_prep(llm, q):
    from pipeline.question_prep import PROMPT_VERSION
    key = f"{qa_min.MODEL}|v{PROMPT_VERSION}|{q}"
    cache = json.loads(PREP_CACHE_PATH.read_text(encoding="utf-8")) if PREP_CACHE_PATH.exists() else {}
    if key not in cache:
        cache[key], _ = prepare(llm, qa_min.MODEL, q)
        PREP_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        PREP_CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return cache[key]


LLM_STATS = {"calls": 0, "seconds": 0.0, "prompt_tokens": 0, "completion_tokens": 0}
SERIAL_TOOLS = "--serial-tools" in sys.argv
VECTOR_ONLY = int(sys.argv[sys.argv.index("--vector-only") + 1]) if "--vector-only" in sys.argv else 0   # 속도 비교용 (병렬 도구 호출 전 방식)


def ask(q, chunks, llm, model, N, ui_mod=None):
    LLM_STATS.update(calls=0, seconds=0.0, prompt_tokens=0, completion_tokens=0)
    t0 = time.time()
    r = _ask(q, chunks, llm, model, N, ui_mod)
    r["timing"] = {"total_s": round(time.time() - t0, 1), "llm_calls": LLM_STATS["calls"],
                   "llm_s": round(LLM_STATS["seconds"], 1), "prompt_tokens": LLM_STATS["prompt_tokens"],
                   "completion_tokens": LLM_STATS["completion_tokens"], "model": qa_min.MODEL}
    print("timing", r["timing"], flush=True)
    return r


# ------------------------------------------------------------------ 질문 처리 그래프 (LangGraph, 2026-10-23 사용자 결정: 설계 맞추기)
# 노드: prepare(질문 준비 LLM) -> resolve(이름·모드) -> [ask_back] | entry(벡터·모드 입구)
#       -> [list_tools | list_code | vector_only] | walk(그래프 따라가기) -> evidence(근거 고르기)
#       -> [END: 채점용] | code(코드 도구) -> answer(답변 LLM)
from typing import Any, TypedDict


class QAState(TypedDict, total=False):
    question: str
    ui_mod: Any
    log: list
    prep: dict
    qe: str
    name_start: list
    nss: set
    asks: list
    scoped: bool
    notes: list
    hits: list
    vec_start: list
    start: list
    qv: Any
    vec_walk: list
    reached: list
    paths: list
    collected: dict
    stages: dict
    result: dict


def build_graph(chunks, llm, model, N):
    from langgraph.graph import END, StateGraph

    def prepare(s):
        log = []
        prep = cached_prep(llm, s["question"])
        log.append(f"prep: {json.dumps(prep, ensure_ascii=False)}")
        return {"log": log, "prep": prep, "qe": prep["question_en"]}

    def resolve(s):
        log = list(s["log"])
        name_start, nss, asks, scoped, notes = resolve_v2(s["prep"], N, log, s.get("ui_mod"))
        return {"log": log, "name_start": name_start, "nss": nss, "asks": asks, "scoped": scoped, "notes": notes}

    def ask_back(s):
        r = {"question": s["question"], "ask": qa_min.ask_message(s["question"], s["asks"], N), "log": s["log"]}
        print(json.dumps(r, ensure_ascii=False, indent=1), flush=True)
        return {"result": r}

    def entry(s):
        log, prep, qe, nss, name_start = list(s["log"]), s["prep"], s["qe"], s["nss"], s["name_start"]
        scoped, notes = s["scoped"], s["notes"]
        # 질문 속 모드가 확실하고 이름이 모두 그 모드 안에서 찾아졌으면 벡터 입구를 그 모드로 좁힌다
        sure = (MOD_SCOPE and (MOD_SCOPE != "llm" or prep.get("scope") == "single_mod") and nss and prep["mods"]
                and not notes
                and all(ns_of(n) in nss for n in name_start if short(n).startswith(("item:", "block:"))))
        if sure:
            log.append(f"mod scope: 벡터 입구를 {sorted(nss)} + 바닐라·퀘스트·팩 가이드로 좁힘")
        hits, vec_start = chunks.search(model, qe, nss if (scoped or sure) else None, shared=bool(sure) and not scoped)
        if K_BM25:   # 단어 일치 입구 (시험)
            bh, bn = chunks.bm25(" ".join([qe] + prep["names"]), K_BM25)
            log.append(f"entry(bm25): {[(short(c), sc) for c, sc in bh]}")
            vec_start += [n for n in bn if n not in vec_start]
        if FB_PIVOTS:   # 데이터 다리 (시험)
            vec_start += [n for n in feedback(hits, chunks, qv_of(model, qe), log) if n not in vec_start]
        if nss and K_MOD and not scoped and not sure:   # 모드를 말한 질문: 그 모드(+애드온) 안 상위 K_MOD 개
            mh, mn = chunks.search(model, qe, nss, k=K_MOD, theta=THETA_MOD)
            log.append(f"entry(mod vector): {[(short(c), sc) for c, sc in mh]}")
            vec_start += [n for n in mn if n not in vec_start]
        log.append(f"entry(name): {[short(n) for n in name_start]}")
        log.append(f"entry(vector): {[(short(c), sc) for c, sc in hits]}")
        if prep["type"] == "list" and not name_start:
            log.append("list: 이름 입구가 없어 조회형으로 처리 (성질로 고르는 목록은 벡터+LLM)")
        return {"log": log, "hits": hits, "vec_start": vec_start, "start": list(dict.fromkeys(name_start + vec_start))}

    def list_tools(s):
        log = list(s["log"])
        groups = recipe_results({k: {it["id"]: it for it in v}
                                 for k, v in list_path(s["name_start"], [], model, log).items()}, log)
        ans, kept = list_with_tools(llm, s["qe"], groups, log)
        r = {"question": s["question"], "question_en": s["qe"], "type": "list", "answer": ans, "log": log,
             "start_nodes": [short(n) for n in s["name_start"]],
             "stages": {"entry": [short(n) for n in s["start"]],
                        "reached": [it["id"] for v in groups.values() for it in v.values()],
                        "evidence": [it["id"] for v in kept.values() for it in v.values()]}}
        print(json.dumps({k: r[k] for k in ("question", "answer")}, ensure_ascii=False, indent=1)[:3000], flush=True)
        return {"result": r}

    def list_code(s):   # 채점용 (답변 LLM 없이): 코드가 나열
        log = list(s["log"])
        groups = list_path(s["name_start"], s["prep"].get("filter") or [], model, log)
        r = {"question": s["question"], "question_en": s["qe"], "type": "list", "answer": format_list(groups),
             "list": groups, "start_nodes": [short(n) for n in s["name_start"]], "log": log,
             "stages": {"entry": [short(n) for n in s["start"]],
                        "reached": [it["id"] for v in groups.values() for it in v],
                        "evidence": [it["id"] for v in groups.values() for it in v]}}
        return {"result": r}

    def vector_only(s):   # 기준선: 질문 벡터 상위 K 개 청크가 곧 근거
        vh, _ = chunks.search(model, s["qe"], k=VECTOR_ONLY, theta=-1)
        ev = {c: chunks.by_id[c] for c, _ in vh}
        nodes = [short(n) for c in ev.values() for n in c["node_ids"]]
        stages = {"entry": nodes, "reached": nodes, "evidence": nodes,
                  "evidence_chunks": [{"id": short(k), "nodes": [short(n) for n in c["node_ids"]],
                                       "tokens": n_tokens(c["text"]), "merged": False} for k, c in ev.items()]}
        return {"result": {"question": s["question"], "question_en": s["qe"], "stages": stages,
                           "log": s["log"] + ["vector only"], "paths": []}}

    def walk_node(s):
        log = list(s["log"])
        qv = model.encode([s["qe"]], normalize_embeddings=True, prompt_name="query")[0]
        # 벡터 입구는 상위 VEC_WALK 개에서만 따라간다 (나머지는 입구·근거로만)
        vec_walk = list(dict.fromkeys(n for cid, sc in s["hits"][:VEC_WALK] if sc >= THETA_FIND
                                      for n in chunks.by_id[cid]["node_ids"]))
        reached, paths = walk(s["start"], s["name_start"] + vec_walk, s["nss"], qv, chunks, log)
        if SIB_MAX:
            seeds = set(s["name_start"]) | set(vec_walk) | set(walk.how_of)
            reached = config_siblings(reached, walk.hop_of, log, seeds)
        return {"log": log, "qv": qv, "vec_walk": vec_walk, "reached": reached, "paths": paths}

    def evidence(s):
        log = list(s["log"])
        collected, stages = select_evidence(s, chunks, log)
        log.append(f"walk: 노드 {len(s['reached'])}개, 근거 {len(collected)}개")
        out = {"log": log, "collected": collected, "stages": stages}
        if NO_ANSWER:   # 단계별 채점용: 답변·코드 도구 LLM 을 부르지 않는다
            out["result"] = {"question": s["question"], "question_en": s["qe"], "stages": stages, "log": log,
                             "paths": s["paths"]}
        return out

    def code(s):
        log, collected = list(s["log"]), dict(s["collected"])
        explore_code(llm, s["qe"], collected, log)
        return {"log": log, "collected": collected}

    def answer(s):
        ans, usage = qa_min.answer(llm, "\n".join([s["qe"]] + s["notes"]), s["collected"])
        r = {"question": s["question"], "question_en": s["qe"], "answer": ans.get("answer"),
             "evidence_ids": [short(i) for i in ans.get("evidence_ids", [])],
             "common_knowledge_used": ans.get("common_knowledge_used", []),
             "start_nodes": [short(n) for n in s["start"]], "paths": s["paths"][:200], "log": s["log"],
             "stages": dict(s["stages"])}
        r["stages"]["answer"] = r["evidence_ids"]
        r["collected"] = {short(k): {"text": c["text"], "node_ids": [short(n) for n in c["node_ids"]], "kind": c.get("kind")}
                          for k, c in s["collected"].items()}
        print(json.dumps({k: r[k] for k in ("question", "answer", "evidence_ids")}, ensure_ascii=False, indent=1),
              flush=True)
        return {"result": r}

    def after_entry(s):
        if s["prep"]["type"] == "list" and s["name_start"]:
            return "list_tools" if (LIST_TOOL and not NO_ANSWER) else "list_code"
        return "vector_only" if VECTOR_ONLY else "walk"

    g = StateGraph(QAState)
    for name, fn in [("prepare", prepare), ("resolve", resolve), ("ask_back", ask_back), ("entry", entry),
                     ("list_tools", list_tools), ("list_code", list_code), ("vector_only", vector_only),
                     ("walk", walk_node), ("evidence", evidence), ("code", code), ("answer", answer)]:
        g.add_node(name, fn)
    g.set_entry_point("prepare")
    g.add_edge("prepare", "resolve")
    g.add_conditional_edges("resolve", lambda s: "ask_back" if s["asks"] else "entry", ["ask_back", "entry"])
    g.add_conditional_edges("entry", after_entry, ["list_tools", "list_code", "vector_only", "walk"])
    g.add_edge("walk", "evidence")
    g.add_conditional_edges("evidence", lambda s: END if NO_ANSWER else "code", ["code", END])
    g.add_edge("code", "answer")
    for n in ("ask_back", "list_tools", "list_code", "vector_only", "answer"):
        g.add_edge(n, END)
    return g.compile()


_GRAPHS = {}


def _ask(q, chunks, llm, model, N, ui_mod=None):
    key = (id(chunks), id(llm), id(model), id(N))
    if key not in _GRAPHS:
        _GRAPHS[key] = build_graph(chunks, llm, model, N)
    return _GRAPHS[key].invoke({"question": q, "ui_mod": ui_mod})["result"]


def select_evidence(s, chunks, log):
    """도착한 노드 -> 답변 LLM 에 넣을 근거 청크 (순서·합치기·상한). evidence 노드가 부른다"""
    prep, start, name_start, vec_start = s["prep"], s["start"], s["name_start"], s["vec_start"]
    reached, hits, qv, vec_walk = s["reached"], s["hits"], s["qv"], s["vec_walk"]
    collected = {}
    drop = set()
    if EV_MAX_VEC:   # 순위가 낮은 벡터 입구는 근거에서 뺀다 (따라가기로도 도착했으면 남김)
        drop = {n for n in vec_start[EV_MAX_VEC:] if n not in name_start and n not in walk.how_of}
    slugs = [re.sub(r"[^a-z0-9]+", "_", x.lower()).strip("_") for x in prep["names"]]
    for n in reached:
        if n in drop:
            continue
        if n in walk.terminal and n not in start and not any(sl and sl in short(n).lower() for sl in slugs):
            continue
        if EV_SKIP_RECIPE_ITEMS and walk.how_of.get(n, "").endswith("-[slots]-ingredients-"):
            continue
        c = chunks.by_node.get(n)
        if c:
            collected[c["chunk_id"]] = c
    collected.update(code_chunks([n for n in reached if short(n).startswith(("class:", "method:"))]))
    # 진단용: 근거 노드마다 입구에서 몇 걸음, 지나온 다리 중 가장 큰 이웃 수, 출발 입구와 그 점수
    entry_score = {n: "name" for n in name_start}
    for cid, sc in hits:
        for n in chunks.by_id[cid]["node_ids"]:
            entry_score.setdefault(n, sc)

    def trace(n):
        deg, cur, steps = 0, n, 0
        while cur in walk.via_of and steps < 10:
            cur, d = walk.via_of[cur]
            deg, steps = max(deg, d), steps + 1
        return {"hop": walk.hop_of.get(n, 0), "max_bridge": deg, "root": short(cur),
                "root_score": entry_score.get(cur, "other")}

    def path_score(n):
        """길 점수 = 출발 입구 점수 × 걸음마다 HOP_DECAY × 허브 감점 (시험용 order=path)"""
        m = trace(n)
        base = 1.0 if m["root_score"] == "name" else (m["root_score"] if isinstance(m["root_score"], float)
                                                     else THETA_FIND)
        hub = min(1.0, HUB_CAP / m["max_bridge"]) if m["max_bridge"] else 1.0
        return base * (EV_HOP_DECAY ** m["hop"]) * hub

    # 근거 순서와 상한 (retrieval_config.yaml evidence). walk(쓰는 값): 입구 청크 -> 따라간 순서
    first = [chunks.by_node[n]["chunk_id"] for n in start if n in chunks.by_node and n not in drop]
    if EV_ORDER == "path":
        head = [chunks.by_node[n]["chunk_id"] for n in name_start if n in chunks.by_node]
        head += [k for k, c in collected.items() if c.get("kind") == "code"]
        rest = [k for k in dict.fromkeys(first + list(collected)) if k not in head]
        score = {k: max(path_score(n) for n in (chunks.by_id.get(k) or collected[k])["node_ids"]) for k in rest}
        order = list(dict.fromkeys(head + sorted(rest, key=lambda k: -score[k])))
    elif EV_ORDER == "hop_sim":
        hop_of, vw = walk.hop_of, set(vec_walk)
        head = [chunks.by_node[n]["chunk_id"] for n in name_start + vec_walk if n in chunks.by_node]
        head += [k for k, c in collected.items() if c.get("kind") == "code"]
        rest = [k for k in dict.fromkeys(first + list(collected)) if k not in head]
        node_hop = {}
        for k in rest:
            c = chunks.by_id.get(k) or collected.get(k)
            hs = [max(hop_of.get(n, 1), 1) for n in c["node_ids"] if n not in vw] or [1]
            node_hop[k] = min(hs)
        sim = {k: chunks.chunk_sim(k, qv) for k in rest}
        order = list(dict.fromkeys(head + sorted(rest, key=lambda k: (node_hop[k], -sim[k]))))
    elif EV_ORDER == "sim":
        head = [chunks.by_node[n]["chunk_id"] for n in name_start if n in chunks.by_node]
        head += [k for k, c in collected.items() if c.get("kind") == "code"]
        rest = [k for k in dict.fromkeys(first + list(collected)) if k not in head]
        sim = {k: chunks.chunk_sim(k, qv) for k in rest}
        order = list(dict.fromkeys(head + sorted(rest, key=lambda k: -sim[k])))
    else:
        order = list(dict.fromkeys(first + list(collected)))
    # 도착한 클래스·메서드 코드는 이름 입구 바로 뒤에 둔다 (맨 뒤에 붙으면 근거 상한에서 잘려 코드 도구가 안 불림)
    code_k = [k for k, c in collected.items() if c.get("kind") == "code"][:CODE_FIRST]
    if code_k:
        name_k = [chunks.by_node[n]["chunk_id"] for n in name_start if n in chunks.by_node]
        order = list(dict.fromkeys([k for k in order if k in name_k] + code_k + order))
    pool = {**{k: chunks.by_id[k] for k in order if k in chunks.by_id}, **collected}
    order = merge_same_kind(order, pool, walk.hop_of, log, slugs)
    if CHUNK_TOKENS:
        big = [k for k in order if n_tokens(pool[k]["text"]) > CHUNK_TOKENS]
        if big:
            log.append(f"big chunk: {CHUNK_TOKENS} 토큰 넘는 청크 {len(big)}개 뺌 {[short(k) for k in big][:5]}")
            order = [k for k in order if k not in big]
    order, total = order[:MAX_CHUNKS], 0
    if EV_TOKENS:   # 토큰 상한 (시험): 넘치는 청크부터 뺀다 (첫 청크는 항상 넣음)
        keep_k = []
        for k in order:
            t = n_tokens(pool[k]["text"])
            if keep_k and total + t > EV_TOKENS:
                continue
            keep_k.append(k)
            total += t
        order = keep_k
    collected = {k: pool[k] for k in order if k in pool}
    path_meta = {short(n): trace(n) for c in collected.values() for n in c["node_ids"]}
    stages = {"entry": [short(n) for n in start], "reached": [short(n) for n in reached],
              "evidence": sorted({short(n) for c in collected.values() for n in c["node_ids"]}),
              # 근거 청크 순서대로 (채점: 정답 청크 비율, 첫 정답 순위, 토큰)
              "evidence_chunks": [{"id": short(k), "nodes": [short(n) for n in c["node_ids"]],
                                   "tokens": n_tokens(c["text"]), "merged": bool(c.get("merged"))}
                                  for k, c in collected.items()],
              "path_meta": path_meta}
    return collected, stages


if __name__ == "__main__":
    main()
