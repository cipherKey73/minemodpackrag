"""5단계. 그래프 적재 (Neo4j). 덤프·소스·KubeJS 원본 파일에서 바로 만든다.

- 노드: 덤프 레코드 그대로 (어떤 파일이 어떤 노드인지는 graph_schema.yaml)
- 관계: relations.json 의 이름·방향·evidence·status 그대로 (뒤집기·이름 변경·합치기 없음).
  graph_schema.yaml 의 approved_relations 에 없는 이름도 원본 그대로 적재하고 보고서에 '승인 대기'로 표시
- 관계 끝점에만 나오는 연결점 노드는 graph_schema.yaml 의 endpoint_labels 로 만든다 (node_id, index 만)
- 끝점 라벨이 정해지지 않은 관계는 적재하지 않고 개수를 기록
- 코드 (클래스 규칙): 소스는 덤프에 이미 있는 Class 노드에만 붙인다. 소스에만 있는 클래스는 노드로 만들지 않는다.
  Method·Event 와 소스 관계(임시 이름)는 그래프에 있는 클래스의 것만

실행: python -m pipeline.step5_load_graph     (DB 의 Node 를 지우고 다시 적재)
출력: data/build/load_report.json
"""
from collections import Counter, defaultdict

from pipeline.common import BUILD, write_json
from pipeline.neo4j_http import run
from pipeline.records import (
    CONNECTOR_PREFIX, INDEX_LABELS, SCHEMA, SOURCE_REL_NAMES, code_units, dump_nodes,
    dump_relations, script_units, unknown_dump_files,
)

BATCH = 5000


class Loader:
    def __init__(self):
        self.ids = set()
        self.node_counts = Counter()
        self.buf = defaultdict(list)

    def node(self, label, props, merge):
        key = (label, merge)
        self.buf[key].append(props)
        if props["node_id"] not in self.ids:
            self.ids.add(props["node_id"])
            self.node_counts[label] += 1
        if len(self.buf[key]) >= BATCH:
            self.flush(key)

    def flush(self, key=None):
        for k in ([key] if key else list(self.buf)):
            rows = self.buf.pop(k, [])
            if not rows:
                continue
            label, merge = k
            run(f"UNWIND $rows AS row MERGE (n:Node {{node_id: row.node_id}}) "
                f"SET n {'+=' if merge else '='} row SET n:`{label}`", rows=rows)


def load_rels(rows_by_name):
    for name, rows in rows_by_name.items():
        for i in range(0, len(rows), BATCH):
            run(f"UNWIND $rows AS row MATCH (a:Node {{node_id: row.s}}) MATCH (b:Node {{node_id: row.t}}) "
                f"CREATE (a)-[r:`{name}`]->(b) SET r += row.p", rows=rows[i:i + BATCH])


def main():
    run("CREATE CONSTRAINT node_id IF NOT EXISTS FOR (n:Node) REQUIRE n.node_id IS UNIQUE")
    run("MATCH (n:Node) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 10000 ROWS")
    L, stats = Loader(), Counter()

    print("덤프 노드...")
    for label, props, _ in dump_nodes():
        L.node(label, props, merge=False)
    L.flush()

    print("덤프 관계...")
    rels = list(dump_relations())
    for r in rels:
        for nid in (r["source"], r["target"]):
            label = CONNECTOR_PREFIX.get(nid.split(":", 1)[0])
            if label and nid not in L.ids:
                L.node(label, {"node_id": nid, "index": label in INDEX_LABELS}, merge=True)
    L.flush()
    graph_classes = {i for i in L.ids if i.startswith("class:")}

    print("소스 노드 (클래스 규칙)...")
    src_rels, kept_methods = defaultdict(list), set()
    for kind, *rest in code_units(stats):
        if kind == "node":
            label, props = rest
            if label == "Class":
                if props["node_id"] in graph_classes:
                    L.node("Class", props, merge=True)
                else:
                    stats["source_class_not_in_graph"] += 1
            elif label == "Method":
                if f"class:{props['class_name']}" in graph_classes:
                    L.node("Method", props, merge=True)
                    kept_methods.add(props["node_id"])
                else:
                    stats["method_of_class_not_in_graph"] += 1
            elif label == "Event":
                # Event 는 색인층 입구. 관계 없이 노드만 (코드로는 find_usages)
                L.node("Event", props, merge=True)
        elif kind == "rel":
            name, s, t, p = rest
            if s in graph_classes and t in kept_methods:
                src_rels[name].append({"s": s, "t": t, "p": p})
    for s in script_units():
        L.node("Script", s, merge=False)
    L.flush()

    by_name, skipped, loaded = defaultdict(list), Counter(), Counter()
    for r in rels:
        triple = f"{r['source'].split(':')[0]} -{r['relation']}-> {r['target'].split(':')[0]}"
        if r["source"] in L.ids and r["target"] in L.ids:
            by_name[r["relation"]].append({"s": r["source"], "t": r["target"],
                                           "p": {"evidence": r["evidence"], "status": r["status"]}})
            loaded[triple] += 1
        else:
            skipped[triple] += 1
    load_rels(by_name)
    print("소스 관계...")
    load_rels(src_rels)

    db_nodes = {r["label"]: r["nodes"] for r in run(
        "MATCH (n:Node) UNWIND [l IN labels(n) WHERE l <> 'Node'] AS label RETURN label, count(*) AS nodes")}
    db_rels = {r["rel"]: r["n"] for r in run("MATCH ()-[r]->() RETURN type(r) AS rel, count(*) AS n")}
    approved = set(SCHEMA["approved_relations"]) | set(SOURCE_REL_NAMES.values())
    report = {"nodes": db_nodes, "relationships": db_rels,
              "unapproved_relations": sorted(set(db_rels) - approved),
              "unknown_dump_files": unknown_dump_files(),
              "dump_relations_loaded_by_triple": dict(loaded),
              "dump_relations_skipped_missing_endpoint": dict(skipped),
              "source_relations": {k: len(v) for k, v in src_rels.items()},
              "stats": dict(stats)}
    write_json(BUILD / "load_report.json", report)
    print(report)


if __name__ == "__main__":
    main()
