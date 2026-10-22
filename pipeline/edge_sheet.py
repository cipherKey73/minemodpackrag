"""간선 의미 시트 만들기 -> data/build/edge_semantics_sheet.csv

(출발 라벨, 관계, 도착 라벨)마다 두 방향(정방향, 역방향) 행을 만든다.
의미 칸(meaning)은 비워 둔다. 사용자가 직접 쓴다.
test_text 는 시험용 임베딩 입력 = "출발 종류 + 원본 관계 이름 + 도착 종류" (방향은 화살표로만 표시).
example_source / example_target 은 DB 의 실제 관계 한 쌍 (node_id 가 가장 작은 것).

실행: python -m pipeline.edge_sheet
"""
import csv

from pipeline.common import BUILD
from pipeline.neo4j_http import run

LABEL = "[l IN labels({v}) WHERE l <> 'Node'][0]"


def main():
    rows = run(
        f"MATCH (a:Node)-[r]->(b:Node) "
        f"WITH {LABEL.format(v='a')} AS from_label, type(r) AS rel, {LABEL.format(v='b')} AS to_label, "
        f"a.node_id AS s, b.node_id AS t "
        f"ORDER BY s, t "
        f"RETURN from_label, rel, to_label, head(collect([s, t])) AS ex "
        f"ORDER BY rel, from_label, to_label")
    out = BUILD / "edge_semantics_sheet.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start_label", "relation", "direction", "end_label",
                    "example_source", "example_target", "test_text", "meaning"])
        for r in rows:
            s, t = r["ex"]
            w.writerow([r["from_label"], r["rel"], "outgoing", r["to_label"], s, t,
                        f"{r['from_label']} -{r['rel']}-> {r['to_label']}", ""])
            w.writerow([r["to_label"], r["rel"], "incoming", r["from_label"], s, t,
                        f"{r['to_label']} <-{r['rel']}- {r['from_label']}", ""])
    print(len(rows) * 2, "rows ->", out)


if __name__ == "__main__":
    main()
