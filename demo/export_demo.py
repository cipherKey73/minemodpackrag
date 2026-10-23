"""시연용 작은 데이터셋 만들기 (라이선스상 재배포 가능한 모드만).

작업 PC 에서 한 번 돌린다. 지금 Neo4j 그래프 + data/build_v2 청크·벡터 + 덤프에서
demo/modset.yaml 의 모드만 골라 demo/data/ 에 쓴다. Neo4j 는 읽기만 한다.

팩 전용 데이터는 뺀다 (라이선스 확인 안 됨):
- 퀘스트, 팩 가이드(kubejs/assets), 팩 동반 모드 설정
- 팩이 덮어쓴 파일 (data/pack.yaml 의 override_files 에 있는 경로) 과 같은 레시피·태그·루트테이블 등
- KubeJS 스크립트가 만든·지운 레시피
- 팩이 기본값에서 바꾼 설정값 (equals_default 가 아닌 Config)
모드 밖 노드(바닐라·다른 모드 아이템 등)는 ID·영어 이름만 남긴 '이름표' 노드로 둔다.

실행: .venv\\Scripts\\python.exe demo\\export_demo.py
"""
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import neo4j_http  # noqa: E402

SET = yaml.safe_load(open(ROOT / "demo" / "modset.yaml", encoding="utf-8"))
MODS = set(SET["mods"])
PACK = yaml.safe_load(open(ROOT / "data" / "pack.yaml", encoding="utf-8"))
PFX = f"{PACK['pack_id']}@{PACK['pack_version']}|"
OUT = ROOT / "demo" / "data"
STUB_KEYS = ("node_id", "id", "name_en", "name", "pack_id", "pack_version", "mod_key")
neo4j_http.DB = PACK["neo4j_database"]
run = neo4j_http.run


def overridden_paths():
    """팩(datapacks·kubejs)이 덮어쓴 data/<ns>/... 경로"""
    out = set()
    jars = Path(PACK["extracted_dir"]) / "jars"
    for name in PACK["override_files"]:
        for line in open(jars / name, encoding="utf-8"):
            p = json.loads(line).get("path")
            if p:
                out.add(p)
    return out


def ns_of(local):
    """팩 층 노드 ID(접두어 뗀 것)의 모드 네임스페이스"""
    kind, _, rest = local.partition(":")
    if "#" in rest:                       # registry_entry:minecraft:fluid#ns:path, tag:minecraft:item#ns:path
        rest = rest.split("#", 1)[1]
    if kind in ("data_file",):            # data_file:data/<ns>/...
        parts = rest.split("/")
        return parts[1] if len(parts) > 1 else ""
    if kind in ("config", "config_file"):  # config:<mod>/<file>.toml#key
        return rest.split("/", 1)[0]
    return rest.split(":", 1)[0]


def resource_paths(local):
    """노드가 팩 덮어쓰기와 겹치는지 볼 data/ 경로 후보"""
    kind, _, rest = local.partition(":")
    if kind == "recipe":
        ns, _, p = rest.partition(":")
        return [f"data/{ns}/recipe/{p}.json"]
    if kind in ("registry_entry", "tag") and "#" in rest:
        reg, _, rid = rest.partition("#")
        ns, _, p = rid.partition(":")
        reg_path = reg.split(":", 1)[1] if reg.startswith("minecraft:") else reg.replace(":", "/")
        if kind == "tag":
            return [f"data/{ns}/tags/{reg_path}/{p}.json", f"data/{ns}/tags/{reg_path}s/{p}.json"]
        return [f"data/{ns}/{reg_path}/{p}.json"]
    return []


LOCAL_PATH = re.compile(r"[A-Za-z]:(?:\\\\|/)(?:[^\"]*?)(?:Instances(?:\\\\|/)[^\\\\/\"]+)(?=\\\\|/)")


def scrub(text):
    """내 PC 경로(C:\\Users\\...\\Instances\\<팩>)를 <instance> 로 바꾼다 (개인 정보)"""
    return LOCAL_PATH.sub("<instance>", text)


def chunk_texts():
    by_node = {}
    for line in open(ROOT / "data" / "build_v2" / "chunks.jsonl", encoding="utf-8"):
        c = json.loads(line)
        for n in c["node_ids"]:
            by_node[n] = c
    return by_node


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    over = overridden_paths()
    chunks = chunk_texts()
    why = Counter()

    # 1. 후보 노드: 팩 층은 네임스페이스로, 공유 층(가이드·클래스·jar JSON)은 mod_key 로
    full = {}
    ids = [r["id"] for r in run("MATCH (n:Node) WHERE n.node_id STARTS WITH $p RETURN n.node_id AS id", p=PFX)]
    ids = [i for i in ids if ns_of(i[len(PFX):]) in MODS
           and i[len(PFX):].split(":", 1)[0] not in ("quest", "chapter", "guide", "script")]
    cand = []
    for i in range(0, len(ids), 2000):
        cand += run("MATCH (n:Node) WHERE n.node_id IN $ids RETURN n.node_id AS id, labels(n) AS l, properties(n) AS p",
                    ids=ids[i:i + 2000])
    for r in cand:
        local = r["id"][len(PFX):]
        kind = local.split(":", 1)[0]
        if any(p in over for p in resource_paths(local)):
            why["팩이 덮어쓴 파일"] += 1
            continue
        props = r["p"]
        if kind == "data_file" and not str(props.get("source", "")).split("@")[0] in MODS:
            why["팩 데이터 파일"] += 1
            continue
        if kind == "config" and not props.get("equals_default"):
            why["팩이 바꾼 설정값"] += 1
            continue
        c = chunks.get(r["id"])
        if kind == "recipe" and c and ('"script"' in c["text"] or '"removed": true' in c["text"]):
            why["KubeJS 로 바뀐 레시피"] += 1
            continue
        full[r["id"]] = (r["l"], props)
    for r in run("MATCH (n:Node) WHERE n.pack_id IS NULL AND split(n.mod_key, '@')[0] IN $mods "
                 "RETURN n.node_id AS id, labels(n) AS l, properties(n) AS p", mods=sorted(MODS)):
        full[r["id"]] = (r["l"], r["p"])
    print("모드 노드", len(full), "제외", dict(why), flush=True)

    # 2. 관계: 고른 노드에서 나가는 것만. 도착이 JEI 칸 목록이면 통째로 넣고, 그 밖은 이름표
    rels, stubs = defaultdict(list), {}

    def out_rels(ids):
        found = []
        ids = list(ids)
        for i in range(0, len(ids), 2000):
            found += run("MATCH (a:Node)-[r]->(b:Node) WHERE a.node_id IN $ids "
                         "RETURN a.node_id AS s, type(r) AS t, properties(r) AS rp, b.node_id AS b, "
                         "labels(b) AS bl, properties(b) AS bp", ids=ids[i:i + 2000])
        return found

    rows = out_rels(full)
    slot_lists = {r["b"]: (r["bl"], r["bp"]) for r in rows if "JeiSlotList" in r["bl"] and r["b"] not in full}
    full.update(slot_lists)
    rows += out_rels(slot_lists)
    # 허브 규칙과 같은 상한: 한 노드가 한 관계로 이름표를 hub_cap 개 넘게 가리키면 그 관계는 넣지 않는다
    # (예: 태그 oritech:mineable/drill -> 블록 1만 6천 개). 목록은 노드 속성(values, ingredients)에 그대로 남는다
    cap = yaml.safe_load(open(ROOT / "pipeline" / "retrieval_config.yaml", encoding="utf-8"))["hub"]["hub_cap"]
    to_stub = Counter((r["s"], r["t"]) for r in rows if r["b"] not in full)
    big = {k for k, v in to_stub.items() if v > cap}
    why["이름표 관계 상한 초과"] = sum(to_stub[k] for k in big)
    rows = [r for r in rows if r["b"] in full or (r["s"], r["t"]) not in big]
    for r in rows:
        rels[r["t"]].append({"s": r["s"], "t": r["b"], "p": r["rp"]})
        if r["b"] not in full and r["b"] not in stubs:
            stubs[r["b"]] = (r["bl"], {k: r["bp"][k] for k in STUB_KEYS if k in r["bp"]})
    print("JEI 칸 목록", len(slot_lists), "이름표", len(stubs), "관계", sum(map(len, rels.values())),
          "뺀 이름표 관계", why["이름표 관계 상한 초과"], flush=True)

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "build_v2").mkdir(parents=True)
    with open(OUT / "graph_nodes.jsonl", "w", encoding="utf-8") as f:
        for nid, (labels, props) in full.items():
            f.write(scrub(json.dumps({"labels": labels, "props": props}, ensure_ascii=False)) + "\n")
        for nid, (labels, props) in stubs.items():
            f.write(json.dumps({"labels": labels, "props": dict(props, demo_stub=True)}, ensure_ascii=False) + "\n")
    with open(OUT / "graph_rels.jsonl", "w", encoding="utf-8") as f:
        for t, rs in rels.items():
            for r in rs:
                f.write(json.dumps(dict(r, type=t), ensure_ascii=False) + "\n")

    # 3. 청크·벡터: 청크의 노드가 모두 고른 노드일 때만
    seen, kept = set(), []
    for line in open(ROOT / "data" / "build_v2" / "chunks.jsonl", encoding="utf-8"):
        c = json.loads(line)
        if all(n in full for n in c["node_ids"]) and c["chunk_id"] not in seen:
            seen.add(c["chunk_id"])
            kept.append(c)
    with open(OUT / "build_v2" / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in kept:
            f.write(scrub(json.dumps(c, ensure_ascii=False)) + "\n")
    src = ROOT / "data" / "build_v2" / "emb_cache" / "qwen3-embedding-0.6b"
    hashes = json.load(open(src / "hashes.json", encoding="utf-8"))
    row = {h: i for i, h in enumerate(hashes)}
    V = np.load(src / "vectors.npy", mmap_mode="r")
    want = sorted({c["hash"] for c in kept if c.get("embed") and c["hash"] in row}, key=lambda h: row[h])
    dst = OUT / "build_v2" / "emb_cache" / "qwen3-embedding-0.6b"
    dst.mkdir(parents=True)
    json.dump(want, open(dst / "hashes.json", "w", encoding="utf-8"))
    np.save(dst / "vectors.npy", np.asarray(V[[row[h] for h in want]], dtype=np.float32))
    print("청크", len(kept), "벡터", len(want), Counter(c["kind"] for c in kept), flush=True)

    # 4. 덤프 일부 (이름 사전·JEI 표시용): 고른 모드 폴더의 lang_en_us, jei_ingredients, mod.json
    for m in MODS:
        for name in ("lang_en_us.json", "jei_ingredients.json", "mod.json"):
            p = Path(PACK["dump_dir"]) / m / name
            if p.exists():
                (OUT / "dump" / m).mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, OUT / "dump" / m / name)

    # 5. 코드: 고른 클래스·메서드의 소스 파일만 (MIT/CC0, 라이선스 전문은 demo/LICENSES)
    files = {p.get("src_file") for _, p in full.values() if p.get("src_file")}
    n = 0
    for rel in files:
        s = Path(PACK["sources_dir"]) / rel
        if s.exists():
            d = OUT / "sources" / rel
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)
            n += 1
    print("소스 파일", n, "/", len(files))
    total = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"전체 {total / 1e6:.1f} MB -> {OUT}")


if __name__ == "__main__":
    main()
