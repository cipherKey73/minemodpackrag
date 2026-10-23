"""그래프 v2 노드에서 청크를 만든다 -> <pack.yaml 폴더>/build_v2/chunks.jsonl

청크 규칙은 v1(step3_chunks.py)과 같다. 원본 레코드 JSON 그대로 + lang_en_us 설명(입력에만, 노드에 복사 안 함).
| 노드 | 청크 text |
|---|---|
| Item·Block (같은 ID, places_block) | {"item", "block", "name_en", "description"} 하나를 공유 |
| Item 또는 Block (짝 없음), Config | 원본 + "description" |
| Mod, Recipe, Quest, Chapter | 원본 (KubeJS 로 제거된 레시피는 원본 필드 removed 를 맨 앞에) |
| 색인층 레지스트리 (Fluid, Chemical, EntityType, Biome, Structure, Enchantment, MobEffect, Attribute, Dimension) | 원본 + "description" |
| GuideEntry | 원문 (text 또는 json) 그대로 + 출처(mod_key/layer, path) |
연결점 노드(Tag, RecipeType, JeiSlotList, ConfigFile, JeiCategory, Class 등)는 청크 없음. 코드·KubeJS 원문은 이번에 임베딩 안 함(결정대로).
청크마다 hash = text 의 sha256 (임베딩 캐시 열쇠).

실행: python -m pipeline.chunks_v2 data/pack.yaml
"""
import bisect
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

from pipeline.graph_v2 import _unjson, read
from pipeline.load_v2 import build

INDEX_REGISTRY_LABELS = ["Fluid", "Chemical", "EntityType", "Biome", "Structure", "Enchantment", "MobEffect",
                         "Attribute", "Dimension"]
PLAIN = ["Mod", "Recipe", "Quest", "Chapter"]
DROP = {"node_id", "pack_id", "pack_version"}   # 적재 때 덧붙인 속성은 청크에 넣지 않는다


class Lang:
    """덤프 lang_en_us 전체. 설명 찾는 규칙은 v1 records.Lang.description 과 같다"""

    def __init__(self, dump_dir):
        self.entries = {}
        for p in sorted(Path(dump_dir).glob("*/lang_en_us.json")):
            d = read(p)
            if isinstance(d, dict):
                self.entries.update(d.get("entries", {}))
        self.keys = sorted(self.entries)

    def _prefix(self, key):
        out = [key] if key in self.entries else []
        i = bisect.bisect_left(self.keys, key + ".")
        while i < len(self.keys) and self.keys[i].startswith(key + "."):
            out.append(self.keys[i])
            i += 1
        return out

    def description(self, rec):
        keys, own = [], []
        for field in ("description_id", "translation_key", "translationKey", "descriptionId"):
            if isinstance(rec.get(field), str):
                own.append(rec[field])
                keys += self._prefix(rec[field])
        rid = rec.get("id")
        if isinstance(rid, str) and ":" in rid and not rid.startswith("config:"):
            ns, path = rid.split(":", 1)
            for head in ("description", "tooltip"):
                keys += self._prefix(f"{head}.{ns}.{path}")
        out = {}
        for k in keys:
            if k not in out and (k not in own or "translation_key" in rec):
                out[k] = self.entries[k]
        return out


def record(props):
    return {k: _unjson(v) for k, v in props.items() if k not in DROP}


def chunks(g, lang, counts):
    by = {}
    for nid, (labels, props) in g.nodes.items():
        for l in labels:
            by.setdefault(l, []).append((nid, props))

    def emit(kind, cid, nids, obj, source):
        counts[kind] += 1
        text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
        return {"chunk_id": cid, "node_ids": nids, "kind": kind, "text": text, "source": source,
                "hash": hashlib.sha256(text.encode("utf-8")).hexdigest()}

    def with_desc(rec):
        d = lang.description(rec)
        return {**rec, "description": d} if d else rec

    blocks = {props["id"]: (nid, props) for nid, props in by.get("Block", [])}
    paired = set()
    for nid, props in by.get("Item", []):
        irec = record(props)
        bid = irec.get("places_block")
        if bid == irec["id"] and bid in blocks:
            bnid, bprops = blocks[bid]
            brec = record(bprops)
            paired.add(bid)
            obj = {"item": irec, "block": brec, "name_en": irec.get("name_en") or brec.get("name_en")}
            d = {**lang.description(irec), **lang.description(brec)}
            if d:
                obj["description"] = d
            yield emit("Item+Block", nid, [nid, bnid], obj, "dump")
        else:
            yield emit("Item", nid, [nid], with_desc(irec), "dump")
    for bid, (nid, props) in blocks.items():
        if bid not in paired:
            yield emit("Block", nid, [nid], with_desc(record(props)), "dump")
    for nid, props in by.get("Config", []):
        yield emit("Config", nid, [nid], with_desc(record(props)), "dump")
    for label in PLAIN:
        for nid, props in by.get(label, []):
            rec = record(props)
            if label == "Recipe" and rec.get("removed"):
                rec = {"removed": True, **rec}
            yield emit(label, nid, [nid], rec, "dump" if label in ("Mod", "Recipe") else "ftbquests")
    for label in INDEX_REGISTRY_LABELS:
        for nid, props in by.get(label, []):
            yield emit(label, nid, [nid], with_desc(record(props)), "dump")
    for nid, props in by.get("GuideEntry", []):
        rec = record(props)
        body = rec.get("text") if rec.get("text") is not None else json.dumps(rec.get("json"), ensure_ascii=False)
        head = f"[{rec.get('mod_key') or rec.get('layer')}] {rec['path']}\n"
        yield emit("GuideEntry", nid, [nid], head + body, rec.get("mod_key") or rec.get("layer"))
    yield from data_file_chunks(g, emit)


def data_file_chunks(g, emit):
    """팩 층 최종 jar JSON 파일 중 꺼지지 않은 것(켜짐·모름). 원문 그대로 + 경로·출처·켜짐 표시"""
    for nid, (labels, props) in g.nodes.items():
        if "PackDataFile" in labels and props.get("active") is not False:
            rec = record(props)
            head = f"[{rec['winner']}] {rec['path']} active={rec.get('active')}\n"
            yield emit("PackDataFile", nid, [nid], head + json.dumps(rec.get("json"), ensure_ascii=False), rec["winner"])


def main():
    pack_path = Path(sys.argv[1])
    pack = yaml.safe_load(open(pack_path, encoding="utf-8"))
    g = build(pack)
    lang = Lang(pack["dump_dir"])
    out = pack_path.parent / "build_v2" / "chunks.jsonl"
    counts = Counter()
    with open(out, "w", encoding="utf-8") as f:
        for c in chunks(g, lang, counts):
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print("청크:", dict(counts), "합계", sum(counts.values()), "->", out)


if __name__ == "__main__":
    main()
