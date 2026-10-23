"""덤프 v2 + 추가 원본(퀘스트·가이드·jar JSON)에서 노드와 관계를 만든다. 적재 전 개수 세기와 적재가 같이 쓴다.

원칙 (CLAUDE.md): 구축 데이터에 LLM이 임의로 정한 정보를 넣지 않는다.
- 노드 속성 = 원본 레코드 필드 그대로 (중첩 값은 JSON 문자열). 덧붙이는 것: node_id, pack_id·pack_version(팩 층), mod_key(공유 층)
- 관계 이름 = 원본 필드 경로, 방향 = 필드를 가진 레코드 -> 대상. 어떤 경로를 관계로 만들지는 graph_schema_v2.yaml 표
- 두 층: 팩 층 ID 앞에 "<pack_id>@<pack_version>|", 공유 층(Class·가이드·jar JSON 원본)은 mod_key 로 구분
- 끝점이 없는 관계는 만들지 않고 (출발 라벨, 경로, 도착 라벨)별로 개수만 센다
"""
import glob
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from pipeline.records import to_props

SCHEMA = yaml.safe_load(open(Path(__file__).with_name("graph_schema_v2.yaml"), encoding="utf-8"))
EXTRA_LABEL = SCHEMA["extra_label"]
LABEL_REGISTRY = {v: k for k, v in EXTRA_LABEL.items()}
# 등록 객체 레지스트리는 레지스트리 파일이 아니라 items.json 등에서 노드가 된다
OBJECT_PREFIX = {"minecraft:item": "item", "minecraft:block": "block",
                 "minecraft:block_entity_type": "block_entity_type"}
ID_RE = re.compile(r"^#?[a-z0-9_.\-]+:[a-z0-9_./\-]+$")


def read(p):
    with open(p, encoding="utf-8-sig") as f:
        return json.load(f)


def jsonl(p):
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class Graph:
    def __init__(self, pack):
        self.pack = pack
        self.pfx = f"{pack['pack_id']}@{pack['pack_version']}|"
        self.nodes = {}                       # node_id -> [labels(set), props]
        self.rels = defaultdict(list)         # 관계 이름 -> [(출발, 도착, 속성)]
        self.rel_triples = Counter()          # (출발 라벨, 이름, 도착 라벨) -> 개수
        self.missing = Counter()              # (출발 라벨, 경로, 도착 라벨) -> 끝점 없음 개수
        self.notes = Counter()                # 그 밖에 보고할 개수

    # ------------------------------------------------------------ 기본
    def pk(self, local_id):
        return self.pfx + local_id

    def node(self, nid, labels, props, pack_layer=True):
        props = dict(to_props(props), node_id=nid)
        if pack_layer:
            props.update(pack_id=self.pack["pack_id"], pack_version=str(self.pack["pack_version"]))
        if nid in self.nodes:
            self.nodes[nid][0].update(labels)
            for k, v in props.items():
                self.nodes[nid][1].setdefault(k, v)
            self.notes["node_merged_same_id"] += 1
        else:
            self.nodes[nid] = [set(labels), props]

    def rel(self, name, s, t, props=None):
        self.rels[name].append((s, t, props or {}))

    def label_of(self, nid):
        n = self.nodes.get(nid)
        if not n:
            return None
        ls = n[0] - {"RegistryEntry"}
        return sorted(ls)[0] if ls else "RegistryEntry"

    # ------------------------------------------------------------ ID 규칙
    def reg_id(self, registry, rid):
        if registry in OBJECT_PREFIX:
            return self.pk(f"{OBJECT_PREFIX[registry]}:{rid}")
        return self.pk(f"registry_entry:{registry}#{rid}")

    def target_id(self, label, value):
        """표의 도착 라벨 + 원본 값 -> 노드 ID 후보 (없으면 None)"""
        if isinstance(value, dict):
            if isinstance(value.get("registry"), str) and isinstance(value.get("id"), str):
                return self.reg_id(value["registry"], value["id"])
            value = value.get("id")
        if isinstance(value, int) and label == "RewardTable":
            value = format(value & 0xFFFFFFFFFFFFFFFF, "016X")  # SNBT long -> 보상 테이블 파일의 16진수 id 와 같은 값
        if not isinstance(value, str) or not value:
            return None
        if label.startswith("registry:"):
            return self.reg_id(label[len("registry:"):], value.removeprefix("#"))
        if label.startswith("tag:"):
            return self.pk(f"tag:{label[len('tag:'):]}#{value.removeprefix('#')}")
        if value.startswith("#"):
            regs = self.tag_registries.get(value[1:], [])
            if len(regs) == 1:
                return self.pk(f"tag:{regs[0]}#{value[1:]}")
            self.notes["tag_ref_ambiguous_or_unknown" if regs else "tag_ref_unknown"] += 1
            return None
        if label == "Tag":
            return None  # 태그 자리에 '#' 없는 값 (단일 ID) -> 연결 안 함
        simple = {"Item": "item", "Block": "block", "BlockEntityType": "block_entity_type", "Mod": "mod",
                  "Recipe": "recipe", "Quest": "quest", "Chapter": "chapter", "RewardTable": "reward_table"}
        if label in simple:
            return self.pk(f"{simple[label]}:{value}")
        if label == "Class":
            return self.class_ids.get(value)
        if label in LABEL_REGISTRY:
            return self.reg_id(LABEL_REGISTRY[label], value)
        return None

    # ------------------------------------------------------------ 덤프 (팩 층 + Class 공유 층)
    def load_dump(self):
        root = Path(self.pack["dump_dir"])
        folders = sorted(p for p in root.iterdir() if p.is_dir())
        self.mod_version = {}
        for ns in folders:
            if (ns / "mod.json").exists():
                m = read(ns / "mod.json")
                self.mod_version[m["id"]] = m["version"]
        self.tag_registries = defaultdict(list)
        for ns in folders:
            if (ns / "tags.json").exists():
                for t in read(ns / "tags.json"):
                    self.tag_registries[t["tag"]].append(t["registry"])

        # 클래스: 공유 층. ID = class:<이름>@<owner>@<owner 모드 버전>
        self.class_ids = {}
        classes = []
        for ns in folders:
            if (ns / "classes.json").exists():
                for c in read(ns / "classes.json"):
                    classes.append(c)
        for c in classes:
            owner = c.get("owner") or "_unknown"
            mod_key = f"{owner}@{self.mod_version[owner]}" if owner in self.mod_version else owner
            nid = f"class:{c['name']}@{mod_key}"
            self.class_ids.setdefault(c["name"], nid)
            self.node(nid, {"Class"}, dict(c, mod_key=mod_key), pack_layer=False)

        recipe_ids, jei_rows = set(), []
        for ns in folders:
            f = lambda name: ns / name
            if f("mod.json").exists():
                m = read(f("mod.json"))
                self.node(self.pk(f"mod:{m['id']}"), {"Mod"}, dict(m, mod_key=f"{m['id']}@{m['version']}"))
            for name, label, prefix, key in [("items.json", "Item", "item", "id"),
                                             ("blocks.json", "Block", "block", "id"),
                                             ("block_entity_types.json", "BlockEntityType", "block_entity_type", "id"),
                                             ("recipes.json", "Recipe", "recipe", "id"),
                                             ("jei_categories.json", "JeiCategory", "jei_category", "uid")]:
                if f(name).exists():
                    for r in read(f(name)):
                        self.node(self.pk(f"{prefix}:{r[key]}"), {label}, r)
                        if label == "Recipe":
                            recipe_ids.add(r["id"])
            if f("tags.json").exists():
                for t in read(f("tags.json")):
                    self.node(self.pk(f"tag:{t['registry']}#{t['tag']}"), {"Tag"}, t)
            if f("configs.json").exists():
                for c in read(f("configs.json")):
                    fid = self.pk(f"config_file:{ns.name}/{c['file']}")
                    self.node(fid, {"ConfigFile"}, {k: v for k, v in c.items() if k != "entries"})
                    for e in c.get("entries", []):
                        self.node(self.pk(e["id"]), {"Config"}, dict(e, file=c["file"]))
                        self.rel("entries", fid, self.pk(e["id"]))
            reg = ns / "registries"
            if reg.exists():
                for rf in reg.rglob("*.json"):
                    rel = rf.relative_to(reg).with_suffix("")
                    registry = rel.parts[0] + ":" + "/".join(rel.parts[1:])
                    labels = {"RegistryEntry"} | ({EXTRA_LABEL[registry]} if registry in EXTRA_LABEL else set())
                    for r in read(rf):
                        self.node(self.reg_id(registry, r["id"]), labels, dict(r, registry=registry))
            for jf in glob.glob(str(ns / "jei_recipes" / "*.json")):
                jei_rows.append(read(jf))
            for relf in [f("relations.json")]:
                if relf.exists():
                    for r in read(relf):
                        self.rel(r["relation"], self.pk(r["source"]), self.pk(r["target"]),
                                 {"evidence": r["evidence"], "status": r["status"]})
        shared_rel = root / "_shared" / "relations.json"
        if shared_rel.exists():
            for r in read(shared_rel):
                self.rel(r["relation"], self.pk(r["source"]), self.pk(r["target"]),
                         {"evidence": r["evidence"], "status": r["status"]})

        # KubeJS 레시피 변경: Recipe 노드에 원본 필드 그대로. 제거된 레시피도 Recipe 노드
        kj = root / "kubejs" / "recipe_changes.json"
        if kj.exists():
            for r in read(kj):
                nid = self.pk(f"recipe:{r['id']}")
                if nid in self.nodes:
                    self.nodes[nid][1].update({k: v for k, v in to_props(r).items() if k not in self.nodes[nid][1]})
                else:
                    self.node(nid, {"Recipe"}, r)
                    self.notes["kubejs_recipe_without_server_record" + ("_removed" if r.get("removed") else "")] += 1
                if r.get("script"):
                    sid = self.pk(f"script:{r['script']}")
                    if sid not in self.nodes:
                        self.node(sid, {"Script"}, {"script": r["script"]})
                    self.rel("script", nid, sid, {"script_line": r.get("script_line")})

        # JEI: 카테고리 -recipes-> 레시피, 레시피 -<role>-> 칸 목록, 칸 목록 -ingredients-> 재료
        # JEI 재료 사전 (덤프 jei_ingredients.json): (type, uid) -> 등록 ID. uid 뒤에 하위 종류가 붙은 재료도 이걸로 찾는다
        self.jei_ids = {}
        for ns in folders:
            if (ns / "jei_ingredients.json").exists():
                for i in read(ns / "jei_ingredients.json"):
                    if i.get("id"):
                        self.jei_ids[(i["type"], i["uid"])] = i["id"]
        slot_lists = read(root / "_shared" / "jei_slot_lists.json")
        for key, items in slot_lists.items():
            self.node(self.pk(f"jei_slot_list:{key}"), {"JeiSlotList"}, {"key": key, "ingredients": items})
            for it in items:
                if not isinstance(it, dict):
                    self.notes["jei_slot_item_null"] += 1
                    continue
                t = self.jei_target(it)
                if t:
                    self.rel("ingredients", self.pk(f"jei_slot_list:{key}"), t, {"amount": it.get("amount")})
                else:
                    self.notes[f"jei_ingredient_type_not_node:{it.get('type')}"] += 1
        for jr in jei_rows:
            cid = self.pk(f"jei_category:{jr['category']}")
            for r in jr["recipes"]:
                if not r.get("id"):
                    self.notes["jei_recipe_without_id"] += 1
                    continue
                rid = self.pk(f"recipe:{r['id']}")
                if rid not in self.nodes:
                    # 확인 필요: JEI 에만 있는 레시피 ID -> Recipe 노드, server_record=false
                    self.node(rid, {"Recipe"}, {"id": r["id"], "server_record": False})
                    self.notes["jei_only_recipe"] += 1
                self.rel("recipes", cid, rid, {"index": r.get("index"), "hidden": r.get("hidden")})
                for s in r.get("slots", []):
                    self.rel(s["role"], rid, self.pk(f"jei_slot_list:{s['list']}"),
                             {k: s.get(k) for k in ("slot", "tag", "tag_registry", "name") if s.get(k) is not None})

        # 태그 값
        for nid, (labels, props) in list(self.nodes.items()):
            if "Tag" in labels:
                reg = props["registry"]
                for v in props.get("values") or []:
                    if v.startswith("#"):
                        self.notes["tag_value_is_tag"] += 1
                        continue
                    self.rel("values[]", nid, self.reg_id(reg, v))

    def jei_target(self, it):
        uid = it.get("uid") or ""
        if it.get("type") == "item_stack":
            return self.pk(f"item:{self.jei_ids.get(('item_stack', uid), uid)}")
        if uid.startswith("fluid:"):
            return self.reg_id("minecraft:fluid", uid[len("fluid:"):])
        if uid.startswith("chemical:"):
            return self.reg_id("mekanism:chemical", uid[len("chemical:"):])
        return None

    # ------------------------------------------------------------ 퀘스트 (팩 층)
    def load_quests(self):
        q = Path(self.pack["extracted_dir"]) / "quests"
        for c in jsonl(q / "chapters.jsonl"):
            self.node(self.pk(f"chapter:{c['id']}"), {"Chapter"}, c)
        for x in jsonl(q / "quests.jsonl"):
            self.node(self.pk(f"quest:{x['id']}"), {"Quest"}, x)
        for t in jsonl(q / "reward_tables.jsonl"):
            self.node(self.pk(f"reward_table:{t['raw']['id']}"), {"RewardTable"}, t)

    # ------------------------------------------------------------ 가이드 (공유 층 + 팩이 넣은 가이드)
    def load_guides(self):
        j = Path(self.pack["extracted_dir"]) / "jars"
        for name in ("guides.jsonl", "guides_extra.jsonl"):
            for g in jsonl(j / name):
                self.node(f"guide:{g['mod_key']}/{g['path']}", {"GuideEntry"}, g, pack_layer=False)
        for g in jsonl(j / "pack_guides.jsonl"):
            self.node(self.pk(f"guide:{g['layer']}/{g['path']}"), {"GuideEntry"}, g)

    # ------------------------------------------------------------ jar JSON (리로드 리스너 데이터)
    def load_jar_json(self):
        """공유 층: jar 안 파일 원본 전부 (JarJson). 팩 층: 경로별 이 팩의 최종 파일 (PackDataFile, 이긴 출처·켜짐·이유)
        관계(필드 경로 표)는 jar_json_path_test.md 5절 표 승인 후"""
        mods = {nid.split("|mod:")[1] for nid, (ls, _) in self.nodes.items() if "Mod" in ls}
        shared, final = jar_json_plan(self.pack["extracted_dir"], mods, self.pack.get("override_files", []))
        for r in shared:
            key = r.get("mod_key") or f"jar:{r['jar']}"
            self.node(f"jar_json:{key}/{r['path']}", {"JarJson"}, dict(r, mod_key=key), pack_layer=False)
        for f in final:
            parts = f["path"].split("/")
            self.node(self.pk(f"data_file:{f['path']}"), {"PackDataFile"},
                      dict(f, folder=parts[2], source=f"{parts[1]}/{parts[2]}"))
            self.notes[f"pack_data_file_active_{f['active']}"] += 1

    # ------------------------------------------------------------ 관계 표 (규칙 1, 규칙 2)
    def apply_relation_table(self):
        by_label = defaultdict(list)
        for nid, (labels, _) in self.nodes.items():
            for l in labels:
                by_label[l].append(nid)
        raw_cache = {}
        for row in SCHEMA["relations"]:
            tokens = row["path"].split(".")
            for nid in by_label.get(row["from"], []):
                props = self.nodes[nid][1]
                rec = raw_cache.get(nid)
                if rec is None:
                    rec = raw_cache[nid] = {k: _unjson(v) for k, v in props.items()}
                for value, parent, ctx in walk(rec, tokens, None, {}):
                    t = self.target_id(row["to"], value)
                    if t is None:
                        self.missing[(row["from"], row["path"], row["to"], "값이 ID 아님/해석 불가")] += 1
                        continue
                    ep = dict(ctx)
                    for k in row.get("edge_props", []):
                        if isinstance(parent, dict) and parent.get(k) is not None:
                            ep[k] = parent[k]
                    self.rel(row["path"], nid, t, ep)
        # jar JSON 관계 표: 팩 층 최종 파일 (꺼진 파일 제외), 파일 JSON 안의 경로
        jar_rows = defaultdict(list)
        for row in SCHEMA.get("jar_relations", []):
            jar_rows[row["source"]].append(row)
        for nid in by_label.get("PackDataFile", []):
            props = self.nodes[nid][1]
            rows = jar_rows.get(props.get("source"))
            if not rows or props.get("active") is False:
                continue
            js = _unjson(props.get("json"))
            for row in rows:
                for value, parent, ctx in walk(js, row["path"].split("."), None, {}):
                    t = self.target_id(row["to"], value)
                    if t is None:
                        self.missing[("PackDataFile", row["path"], row["to"], "값이 ID 아님/해석 불가")] += 1
                        continue
                    ep = {k: parent[k] for k in row.get("edge_props", []) if isinstance(parent, dict) and parent.get(k) is not None}
                    self.rel(row["path"], nid, t, ep)
        # 규칙 1: 레지스트리 항목 fields 안의 {registry, id}
        excl_last = set(SCHEMA["rule1_exclude_last"])
        excl_pre = tuple(SCHEMA["rule1_exclude_prefix"])
        excl_first = set(self.pack.get("rule1_exclude_first", []))   # 팩 설정 (pack.yaml)
        for nid in by_label.get("RegistryEntry", []):
            fields = _unjson(self.nodes[nid][1].get("fields"))
            if not isinstance(fields, dict):
                continue
            for path, ref in typed_refs(fields, "fields"):
                segs = [s.removesuffix("[]") for s in path.split(".")]
                if segs[-1] in excl_last or (len(segs) > 1 and segs[1] in excl_first) or any(s.startswith(excl_pre) for s in segs):
                    continue
                t = self.reg_id(ref["registry"], ref["id"])
                if t == nid:
                    continue
                self.rel(path, nid, t)

    # ------------------------------------------------------------ 끝점 확인
    def resolve(self):
        kept = defaultdict(list)
        for name, rows in self.rels.items():
            for s, t, p in rows:
                if s in self.nodes and t in self.nodes:
                    kept[name].append((s, t, p))
                    self.rel_triples[(self.label_of(s), name, self.label_of(t))] += 1
                else:
                    self.missing[(self.label_of(s) or _prefix_of(s, self.pfx), name,
                                  self.label_of(t) or _prefix_of(t, self.pfx), "끝점 노드 없음")] += 1
        self.rels = kept


def _prefix_of(nid, pfx):
    local = nid[len(pfx):] if nid.startswith(pfx) else nid
    if local.startswith("registry_entry:"):
        return "registry_entry:" + local.split(":", 1)[1].split("#")[0]
    return local.split(":", 1)[0] + ":"


def _unjson(v):
    if isinstance(v, str) and v[:1] in "[{":
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


def walk(obj, tokens, parent, ctx):
    """경로 토큰을 따라 (값, 값을 가진 객체, <키> 속성) 를 낸다"""
    if isinstance(obj, list):
        for e in obj:
            yield from walk(e, tokens, parent, ctx)
        return
    if not tokens:
        yield obj, parent, ctx
        return
    if not isinstance(obj, dict):
        return
    tok = tokens[0].removesuffix("[]")
    if tok.startswith("<") and tok.endswith(">"):
        for k, v in obj.items():
            yield from walk(v, tokens[1:], obj, dict(ctx, **{tok[1:-1]: k}))
        return
    if tok in obj and obj[tok] is not None:
        yield from walk(obj[tok], tokens[1:], obj, ctx)


def typed_refs(obj, path):
    if isinstance(obj, dict):
        if isinstance(obj.get("registry"), str) and isinstance(obj.get("id"), str):
            yield path, obj
            return
        for k, v in obj.items():
            yield from typed_refs(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for v in obj:
            yield from typed_refs(v, path + "[]")


# ------------------------------------------------------------ jar JSON 켜짐 판정 (결정 2026-10-22 21:43)
# 스크립트는 mod_loaded, and/or/not 만 판정한다. 그 밖의 조건은 "모름". 덮어쓰기 순서: jar -> datapacks -> kubejs/data


def judge(cond, mods):
    """조건 하나 -> True / False / None(모름)"""
    if not isinstance(cond, dict):
        return None
    t = cond.get("type", "")
    if t in ("neoforge:mod_loaded", "forge:mod_loaded"):
        return cond.get("modid") in mods
    if t in ("neoforge:true", "neoforge:false"):
        return t == "neoforge:true"
    if t in ("neoforge:not", "forge:not"):
        v = judge(cond.get("value"), mods)
        return None if v is None else not v
    if t in ("neoforge:and", "forge:and", "neoforge:or", "forge:or"):
        vals = [judge(c, mods) for c in cond.get("values", [])]
        if t.endswith(":and"):
            return False if False in vals else (None if None in vals else True)
        return True if True in vals else (None if None in vals else False)
    return None


def active_of(js, mods):
    """파일 하나 -> (켜짐 True/False/None, 이유)"""
    if not isinstance(js, dict):
        return True, "조건 없음"
    for key in ("neoforge:conditions", "conditions"):
        conds = js.get(key)
        if isinstance(conds, list) and conds and all(isinstance(c, dict) and "type" in c for c in conds):
            vals = [judge(c, mods) for c in conds]
            if False in vals:
                return False, f"{key} 거짓"
            if None in vals:
                return None, f"{key} 모름: " + ",".join(sorted({c['type'] for c, v in zip(conds, vals) if v is None}))
            return True, f"{key} 참"
    return True, "조건 없음"


def jar_json_plan(extracted_dir, mods, override_files):
    """공유 층(jar 원본 전부)과 팩 층(경로별 최종 파일) 행을 만든다"""
    j = Path(extracted_dir) / "jars"
    shared = jsonl(j / "jar_data.jsonl")
    folders = {r["folder"] for r in shared}
    layers = defaultdict(list)                   # path -> [(출처, json)] 적용 순서대로
    for r in shared:
        layers[r["path"]].append((r.get("mod_key") or f"jar:{r['jar']}", r["json"]))
    for name in override_files:  # pack.yaml override_files (팩마다 다름)
        for r in jsonl(j / name):
            parts = r["path"].split("/")
            if len(parts) > 3 and parts[2] in folders:   # 덤프가 이미 가진 표준 폴더(recipe, tags 등)는 제외
                layers[r["path"]].append((r["layer"], r["json"]))
    final = []
    for path, srcs in layers.items():
        jar_srcs = [s for s, _ in srcs if not s.startswith(("datapacks/", "kubejs/"))]
        winner, js = srcs[-1]
        act, why = active_of(js, mods)
        final.append({"path": path, "winner": winner, "active": act, "reason": why,
                      "sources": [s for s, _ in srcs], "jar_conflict": len(jar_srcs) > 1, "json": js})
    return shared, final


# ------------------------------------------------------------ 소스 코드 (공유 층, 클래스 규칙)
def load_sources(g, sources_dir):
    """받은 소스(sources/<modid>/<version>/.fetched.json)를 그래프에 있는 Class 에만 붙인다 (클래스 규칙).
    Class 노드에 source 원문, Method 노드(그래프에 있는 클래스의 것만), Class -TMP_CLASS_METHOD-> Method (임시 이름).
    Event 노드는 v1 과 같이 노드만. 디컴파일 없음: 공개 저장소 원문만 읽는다."""
    from pipeline import java_split
    from pipeline.records import IMPORT_RE, SOURCE_REL_NAMES, _listener_units, _type_units
    seen_dirs = set()
    for fj in sorted(Path(sources_dir).glob("*/*/.fetched.json")):
        info = json.loads(fj.read_text())
        mod_id, version = fj.parent.parent.name, fj.parent.name
        mod_key = f"{mod_id}@{version}"
        root = Path(info.get("shared_with") or fj.parent)
        if str(root) in seen_dirs:
            continue  # 같은 저장소를 쓰는 모드(Mekanism 4종)는 한 번만 읽는다
        seen_dirs.add(str(root))
        ver = {"source_mod_key": mod_key, "git_repo": info["repo"], "git_ref": info["ref"],
               "git_commit": info["commit"], "git_method": info["method"]}
        for p in sorted(root.rglob("*.java")):
            src = p.read_text(encoding="utf-8", errors="replace")
            rel = str(p.relative_to(Path(sources_dir))).replace("\\", "/")
            try:
                package, tops = java_split.parse(src)
            except Exception:
                g.notes["source_parse_error"] += 1
                continue
            imports = {i.rsplit(".", 1)[-1]: i for i in IMPORT_RE.findall(java_split.mask(src))}
            local = {}

            def collect(td):
                local[td.simple] = td.name
                for mb in td.members:
                    if mb.kind == "type":
                        collect(mb.type_decl)
            for td in tops:
                collect(td)
            ctx = {"src": src, "rel": rel, "ver": ver, "package": package, "imports": imports,
                   "local": local, "methods": []}
            stats = Counter()
            units = list(_type_units_all(tops, ctx, stats, _type_units)) + list(_listener_units(ctx, stats))
            for kind, *rest in units:
                if kind != "node":
                    continue
                label, props = rest
                if label == "Class":
                    name = props["node_id"][len("class:"):]
                    nid = g.class_ids.get(name)
                    if not nid:
                        g.notes["source_class_not_in_graph"] += 1
                        continue
                    g.nodes[nid][1].update(to_props({k: v for k, v in props.items() if k != "node_id"}))
                    g.notes["source_class_attached"] += 1
                elif label == "Method":
                    cid = g.class_ids.get(props["class_name"])
                    if not cid:
                        continue
                    mid = f"{props['node_id']}@{mod_key}"
                    g.node(mid, {"Method"}, dict(props, node_id=mid, mod_key=mod_key), pack_layer=False)
                    g.rel(SOURCE_REL_NAMES["class_method"], cid, mid)
                elif label == "Event":
                    g.node(props["node_id"], {"Event"}, props, pack_layer=False)


def _type_units_all(tops, ctx, stats, type_units):
    for td in tops:
        yield from type_units(td, ctx, covered=False, stats=stats)
