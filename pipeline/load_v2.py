"""덤프 v2 그래프 적재. 먼저 --count 로 개수만 세서 보고하고, 사용자가 확인한 뒤 --load.

실행: python -m pipeline.load_v2 <pack.yaml> --count     (DB 를 건드리지 않음)
      python -m pipeline.load_v2 <pack.yaml> --load      (pack.yaml 의 neo4j_database 에 적재. 이 팩의 노드만 지우고 다시 넣음)
출력: <pack.yaml 폴더>/build_v2/count_report.json, count_report.md
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from dotenv import load_dotenv

from pipeline.graph_v2 import Graph, jar_json_plan, load_sources


def build(pack, with_sources=True):
    g = Graph(pack)
    print("덤프...")
    g.load_dump()
    print("퀘스트·가이드...")
    g.load_quests()
    g.load_guides()
    g.load_jar_json()
    if with_sources and pack.get("sources_dir"):
        print("소스...")
        load_sources(g, pack["sources_dir"])
    print("관계 표...")
    g.apply_relation_table()
    g.resolve()
    return g


def report(g, pack, out_dir):
    labels = Counter()
    for ls, _ in g.nodes.values():
        for l in ls:
            labels[l] += 1
    mods = {nid.split("|mod:")[1] for nid, (ls, _) in g.nodes.items() if "Mod" in ls}
    shared, final = jar_json_plan(pack["extracted_dir"], mods, pack.get("override_files", []))
    jar = {"shared_files": len(shared), "pack_paths": len(final),
           "active": Counter(str(f["active"]) for f in final),
           "unknown_reasons": Counter(f["reason"] for f in final if f["active"] is None).most_common(15),
           "overridden_by_pack": sum(1 for f in final if f["winner"].startswith(("datapacks/", "kubejs/"))),
           "jar_conflicts": sum(f["jar_conflict"] for f in final)}
    # 관계 표가 덮는 범위: 켜진(꺼지지 않은) 팩 파일의 출처 폴더별
    from pipeline.graph_v2 import SCHEMA
    covered = {r["source"] for r in SCHEMA.get("jar_relations", [])}
    by_src = Counter(f"{f['path'].split('/')[1]}/{f['path'].split('/')[2]}" for f in final if f["active"] is not False)
    jar["table_coverage"] = {"sources_total": len(by_src), "sources_in_table": len(covered & set(by_src)),
                             "files_total": sum(by_src.values()),
                             "files_in_table": sum(n for s_, n in by_src.items() if s_ in covered),
                             "top_uncovered": [[s_, n] for s_, n in by_src.most_common() if s_ not in covered][:30]}
    rel_names = Counter({k: len(v) for k, v in g.rels.items()})
    data = {"pack": {k: pack[k] for k in ("pack_id", "pack_name", "pack_version")},
            "nodes_total": len(g.nodes), "nodes_by_label": dict(labels.most_common()),
            "relationships_total": sum(rel_names.values()),
            "relationships_by_name": dict(rel_names.most_common()),
            "relationships_by_triple": [list(k) + [v] for k, v in g.rel_triples.most_common()],
            "missing_endpoint": [list(k) + [v] for k, v in g.missing.most_common()],
            "notes": dict(g.notes), "jar_json": jar}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "count_report.json").write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str),
                                               encoding="utf-8")
    md = [f"# 적재 전 개수 ({pack['pack_name']} {pack['pack_version']})", "",
          f"노드 {len(g.nodes):,} / 관계 {sum(rel_names.values()):,}", "", "## 라벨별 노드", "",
          "| 라벨 | 개수 |", "|---|---:|"]
    md += [f"| {k} | {v:,} |" for k, v in labels.most_common()]
    md += ["", "## 관계 (출발 -이름-> 도착)", "", "| 출발 | 관계 | 도착 | 개수 |", "|---|---|---|---:|"]
    md += [f"| {a} | `{b}` | {c} | {n:,} |" for (a, b, c), n in g.rel_triples.most_common() if n >= 1][:150]
    md += ["", "## 만들지 못한 관계 (상위 60)", "", "| 출발 | 경로 | 도착 | 이유 | 개수 |", "|---|---|---|---|---:|"]
    md += [f"| {a} | `{b}` | {c} | {r} | {n:,} |" for (a, b, c, r), n in g.missing.most_common(60)]
    md += ["", "## 기타", ""] + [f"- {k}: {v:,}" for k, v in sorted(g.notes.items())]
    md += ["", "## jar JSON (적재 전 판정만)", "", f"- 공유 층 원본 파일 {jar['shared_files']:,}, 팩 층 경로 {jar['pack_paths']:,}",
           f"- 켜짐 {jar['active'].get('True', 0):,} / 꺼짐 {jar['active'].get('False', 0):,} / 모름 {jar['active'].get('None', 0):,}",
           f"- 팩이 덮어쓴 경로 {jar['overridden_by_pack']:,}, jar 끼리 같은 경로 {jar['jar_conflicts']:,}"]
    md += [f"- 모름 이유: {r} ({n})" for r, n in jar["unknown_reasons"]]
    tc = jar["table_coverage"]
    md += [f"- 관계 표가 덮는 출처 폴더 {tc['sources_in_table']}/{tc['sources_total']}, 파일 {tc['files_in_table']:,}/{tc['files_total']:,}",
           "- 표 밖 상위 폴더: " + ", ".join(f"{s_} {n}" for s_, n in tc["top_uncovered"][:20])]
    (out_dir / "count_report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:40]))


def main():
    pack_path = Path(sys.argv[1])
    pack = yaml.safe_load(open(pack_path, encoding="utf-8"))
    g = build(pack)
    out = pack_path.parent / "build_v2"
    report(g, pack, out)
    if "--load" in sys.argv:
        load_dotenv(pack.get("env_file"))
        from pipeline.load_v2_db import load
        load(g, pack, out)


if __name__ == "__main__":
    main()
