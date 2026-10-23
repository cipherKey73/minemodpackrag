"""시연용 데이터셋 설치 (git clone 직후 한 번).

demo/data 의 작은 데이터셋(라이선스상 재배포 가능한 모드만)을 이 저장소의 data/ 자리에 두고
Neo4j 와 Chroma 에 넣는다. 다시 임베딩하지 않는다 (벡터는 demo/data 에 들어 있음).

준비: Neo4j 5 이상 실행 중, .env 에 NEO4J_DB_PASSWORD (와 답변용 GMS_KEY)
실행: python demo/setup_demo.py            (Neo4j 데이터베이스가 비어 있어야 함)
      python demo/setup_demo.py --wipe     (그 데이터베이스의 노드를 모두 지우고 넣음)
"""
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo" / "data"
DATA = ROOT / "data"
BATCH = 2000


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    load_dotenv(ROOT / ".env")
    if not os.environ.get("NEO4J_DB_PASSWORD"):
        sys.exit(".env 에 NEO4J_DB_PASSWORD=<Neo4j 비밀번호> 를 넣어 주세요.")
    if (DATA / "pack.yaml").exists() and "--force" not in sys.argv:
        sys.exit("data/pack.yaml 이 이미 있습니다 (실제 데이터를 덮지 않으려고 멈춤). 시연용으로 바꾸려면 --force")

    # 1. 팩 설정과 청크·벡터를 data/ 에
    meta = yaml.safe_load(open(ROOT / "demo" / "modset.yaml", encoding="utf-8"))
    pack = {"pack_id": meta["pack_id"], "pack_name": meta["pack_name"], "pack_version": meta["pack_version"],
            "dump_dir": "demo/data/dump", "extracted_dir": "data/extracted", "sources_dir": "demo/data/sources",
            "neo4j_database": os.environ.get("NEO4J_DATABASE", "neo4j"), "env_file": ".env", "demo": True}
    DATA.mkdir(exist_ok=True)
    (DATA / "build").mkdir(exist_ok=True)   # 이름 벡터 캐시 자리 (pipeline/name_resolve.py 가 여기에 저장)
    if (DATA / "build_v2").exists():
        shutil.rmtree(DATA / "build_v2")
    shutil.copytree(DEMO / "build_v2", DATA / "build_v2")
    yaml.safe_dump(pack, open(DATA / "pack.yaml", "w", encoding="utf-8"), allow_unicode=True, sort_keys=False)
    print("data/pack.yaml, data/build_v2 준비")

    # 2. Neo4j
    sys.path.insert(0, str(ROOT))
    from pipeline import neo4j_http
    neo4j_http.DB = pack["neo4j_database"]
    run = neo4j_http.run
    n = run("MATCH (n) RETURN count(n) AS c")[0]["c"]
    if n and "--wipe" not in sys.argv:
        sys.exit(f"Neo4j 데이터베이스 '{neo4j_http.DB}' 에 노드 {n:,}개가 있습니다. 비우고 넣으려면 --wipe")
    if n:
        run("MATCH (n) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 10000 ROWS")
    run("CREATE CONSTRAINT node_id IF NOT EXISTS FOR (n:Node) REQUIRE n.node_id IS UNIQUE")
    groups = defaultdict(list)
    for line in open(DEMO / "graph_nodes.jsonl", encoding="utf-8"):
        r = json.loads(line)
        groups[tuple(sorted(r["labels"]))].append(r["props"])
    for labels, rows in groups.items():
        lab = "".join(f":`{l}`" for l in labels)
        for i in range(0, len(rows), BATCH):
            run(f"UNWIND $rows AS row MERGE (n:Node {{node_id: row.node_id}}) SET n += row SET n{lab}",
                rows=rows[i:i + BATCH])
    print("노드", sum(map(len, groups.values())))
    rels = defaultdict(list)
    for line in open(DEMO / "graph_rels.jsonl", encoding="utf-8"):
        r = json.loads(line)
        rels[r["type"]].append({"s": r["s"], "t": r["t"], "p": r.get("p") or {}})
    for t, rows in rels.items():
        for i in range(0, len(rows), BATCH):
            run(f"UNWIND $rows AS row MATCH (a:Node {{node_id: row.s}}) MATCH (b:Node {{node_id: row.t}}) "
                f"CREATE (a)-[r:`{t}`]->(b) SET r += row.p", rows=rows[i:i + BATCH])
    print("관계", sum(map(len, rels.values())))

    # 3. Chroma (그래프 입구 벡터, 항목 메타데이터). 저장된 벡터를 그대로 쓴다
    py = sys.executable
    subprocess.run([py, "-m", "pipeline.chroma_load", "data/pack.yaml"], check=True)
    subprocess.run([py, "-m", "service.items"], check=True)
    print("\n완료. 실행: python -m streamlit run app.py")


if __name__ == "__main__":
    main()
