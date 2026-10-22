"""3단계. 청크 생성 -> data/build/chunks.jsonl

청크는 색인층 노드와 답변 근거가 되는 내용층 노드에만 만든다.
연결점 노드(RecipeType, Tag, BlockEntityType, ConfigFile, JeiCategory, 소스 없는 Class,
mod.json 없는 Mod)는 청크가 없다.

| 노드 | 청크 text |
|---|---|
| Item·Block (같은 ID, places_block 으로 이어짐) | {"item": 원본, "block": 원본, "name_en", "description"} 하나를 둘이 공유 |
| Item 또는 Block (짝 없음) | 원본 JSON + "description" |
| Mod (mod.json) | 원본 JSON |
| Recipe | 원본 JSON |
| Config | 원본 JSON + "description" |
| Class(소스)·Method·Script | 원문 그대로 |

"description" = lang_en_us 에서 레코드의 키로 찾은 {원본 키: 원본 값} (records.Lang.description).
청크마다 node_ids(이 청크를 쓰는 노드 ID 목록)와 source(출처)를 넣는다.

실행: python -m pipeline.step3_chunks
"""
import json
from collections import Counter

from pipeline.common import BUILD
from pipeline.records import Lang, code_units, dump_nodes, script_units

CHUNKS_JSONL = BUILD / "chunks.jsonl"


def dump_chunks(lang, counts):
    items, blocks, others = {}, {}, []
    for label, props, rec in dump_nodes():
        if label == "Item":
            items[rec["id"]] = (props, rec)
        elif label == "Block":
            blocks[rec["id"]] = (props, rec)
        elif label in ("Recipe", "Config") or (label == "Mod" and rec is not None):
            others.append((label, props, rec))

    def src(props, rec):
        return {"dump": props["src_file"], "id": rec.get("id")}

    def with_desc(rec):
        d = lang.description(rec)
        return {**rec, "description": d} if d else dict(rec)

    paired = set()
    for iid, (ip, irec) in items.items():
        bid = irec.get("places_block")
        if bid == iid and bid in blocks:
            bp, brec = blocks[bid]
            paired.add(bid)
            obj = {"item": irec, "block": brec, "name_en": irec.get("name_en") or brec.get("name_en")}
            d = {**lang.description(irec), **lang.description(brec)}
            if d:
                obj["description"] = d
            counts["Item+Block"] += 1
            yield {"chunk_id": ip["node_id"], "node_ids": [ip["node_id"], bp["node_id"]],
                   "text": json.dumps(obj, ensure_ascii=False),
                   "source": [src(ip, irec), src(bp, brec)]}
        else:
            counts["Item"] += 1
            yield {"chunk_id": ip["node_id"], "node_ids": [ip["node_id"]],
                   "text": json.dumps(with_desc(irec), ensure_ascii=False), "source": src(ip, irec)}
    for bid, (bp, brec) in blocks.items():
        if bid in paired:
            continue
        counts["Block"] += 1
        yield {"chunk_id": bp["node_id"], "node_ids": [bp["node_id"]],
               "text": json.dumps(with_desc(brec), ensure_ascii=False), "source": src(bp, brec)}
    for label, props, rec in others:
        counts[label] += 1
        obj = with_desc(rec) if label == "Config" else rec
        yield {"chunk_id": props["node_id"], "node_ids": [props["node_id"]],
               "text": json.dumps(obj, ensure_ascii=False), "source": src(props, rec)}


def main():
    lang = Lang()
    counts, stats = Counter(), Counter()
    BUILD.mkdir(parents=True, exist_ok=True)
    with open(CHUNKS_JSONL, "w", encoding="utf-8") as out:
        # embed: 4단계에서 벡터를 계산할지. 코드는 임베딩하지 않음(근거로만), KubeJS 는 보류라 일단 false
        for c in dump_chunks(lang, counts):
            out.write(json.dumps({**c, "embed": True}, ensure_ascii=False) + "\n")
        for kind, *rest in code_units(stats):
            if kind == "chunk":
                c = rest[0]
                counts["Class" if c["chunk_id"].startswith("class:") else "Method"] += 1
                out.write(json.dumps({**c, "embed": False}, ensure_ascii=False) + "\n")
        for s in script_units():
            counts["Script"] += 1
            c = {"chunk_id": s["node_id"], "node_ids": [s["node_id"]], "text": s["source"],
                 "source": {"file": s["src_file"], "start_line": s["src_start_line"],
                            "end_line": s["src_end_line"]}, "embed": False}
            out.write(json.dumps(c, ensure_ascii=False) + "\n")
    print("청크:", dict(counts), "합계", sum(counts.values()))


if __name__ == "__main__":
    main()
