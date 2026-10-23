"""그래프 v2 를 Neo4j 에 넣는다 (load_v2.py --load 에서 부른다).

- 모든 노드에 공통 라벨 Node + 종류 라벨. node_id 유일 제약
- 이 팩(pack_id·pack_version)의 노드는 지우고 다시 넣는다. 공유 층 노드(Class·가이드)는 MERGE (다른 팩과 같이 씀)
- 첫 적재 때 v1 그래프(pack_id 속성 없는 노드)는 사용자 결정(2026-10-23)으로 전부 지운다
"""
import json
import os
from collections import Counter, defaultdict

BATCH = 5000


def load(g, pack, out_dir):
    os.environ["NEO4J_DATABASE"] = pack["neo4j_database"]
    from pipeline import neo4j_http
    neo4j_http.DB = pack["neo4j_database"]
    run = neo4j_http.run

    print("v1 그래프·이 팩의 이전 적재 지우기...")
    run("MATCH (n) WHERE n.pack_id IS NULL AND n.mod_key IS NULL OR n.pack_id = $p "
        "CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 10000 ROWS", p=pack["pack_id"])
    for r in run("SHOW CONSTRAINTS YIELD name"):
        run(f"DROP CONSTRAINT `{r['name']}` IF EXISTS")
    for r in run("SHOW INDEXES YIELD name, type WHERE type <> 'LOOKUP'"):
        run(f"DROP INDEX `{r['name']}` IF EXISTS")
    run("CREATE CONSTRAINT node_id IF NOT EXISTS FOR (n:Node) REQUIRE n.node_id IS UNIQUE")
    # 이전 적재에서 생긴 공유 층 관계 중복 정리 (같은 두 노드 사이 같은 이름 관계는 하나만)
    run("MATCH (a:Node)-[r]->(b:Node) WHERE a.pack_id IS NULL AND b.pack_id IS NULL "
        "WITH a, b, type(r) AS t, collect(r) AS rs WHERE size(rs) > 1 "
        "UNWIND rs[1..] AS dup DELETE dup")

    print("노드...")
    groups = defaultdict(list)
    for nid, (labels, props) in g.nodes.items():
        groups[tuple(sorted(labels))].append(props)
    done = 0
    for labels, rows in groups.items():
        lab = "".join(f":`{l}`" for l in labels)
        for i in range(0, len(rows), BATCH):
            run(f"UNWIND $rows AS row MERGE (n:Node {{node_id: row.node_id}}) SET n += row SET n{lab}",
                rows=rows[i:i + BATCH])
            done += len(rows[i:i + BATCH])
        print(f"  {labels} {len(rows):,} (누적 {done:,})")

    print("관계...")
    # 팩 노드는 위에서 지웠으므로 팩 노드가 끼는 관계는 CREATE.
    # 공유 층 노드끼리의 관계(Class -superclass-> Class 등)는 다시 적재해도 남아 있으므로 MERGE (중복 방지)
    for name, rows in g.rels.items():
        for i in range(0, len(rows), BATCH):
            part = [{"s": s, "t": t, "p": {k: v for k, v in p.items() if v is not None}} for s, t, p in rows[i:i + BATCH]]
            create = [r for r in part if r["s"].startswith(g.pfx) or r["t"].startswith(g.pfx)]
            merge = [r for r in part if not (r["s"].startswith(g.pfx) or r["t"].startswith(g.pfx))]
            if create:
                run(f"UNWIND $rows AS row MATCH (a:Node {{node_id: row.s}}) MATCH (b:Node {{node_id: row.t}}) "
                    f"CREATE (a)-[r:`{name}`]->(b) SET r += row.p", rows=create)
            if merge:
                run(f"UNWIND $rows AS row MATCH (a:Node {{node_id: row.s}}) MATCH (b:Node {{node_id: row.t}}) "
                    f"MERGE (a)-[r:`{name}`]->(b) SET r += row.p", rows=merge)
        print(f"  {name} {len(rows):,}")

    nodes = {r["l"]: r["c"] for r in run("MATCH (n:Node) UNWIND labels(n) AS l RETURN l, count(*) AS c")}
    rels = {r["t"]: r["c"] for r in run("MATCH ()-[r]->() RETURN type(r) AS t, count(*) AS c")}
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = {"nodes": nodes, "relationships": rels,
           "missing_endpoint": [list(k) + [v] for k, v in g.missing.most_common()],
           "relationships_by_triple": [list(k) + [v] for k, v in g.rel_triples.most_common()],
           "notes": dict(g.notes)}
    (out_dir / "load_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("노드", sum(v for k, v in nodes.items() if k == "Node"), "관계", sum(rels.values()))
