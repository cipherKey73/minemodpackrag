"""덤프·소스·KubeJS 에서 노드, 관계, 청크 재료를 꺼낸다. 3단계(청크)와 5단계(그래프)가 같이 쓴다.

원칙 (CLAUDE.md): 구축 데이터에 LLM이 임의로 정한 정보를 넣지 않는다.
- 노드 속성 = 원본 JSON 필드 그대로. Neo4j 가 담지 못하는 중첩 값만 같은 키에 JSON 문자열.
  덧붙이는 속성: node_id(설계 식별자), index(설계 색인층), src_file 등 출처.
- 관계 = relations.json 의 이름·방향·evidence·status 그대로.
- 소스에서 나오는 관계 이름은 사용자가 정할 때까지 임시 이름 (SOURCE_REL_NAMES).
"""
import bisect
import json
import re
from collections import Counter
from pathlib import Path

import yaml

from pipeline import java_split, kubejs_split
from pipeline.common import (
    DUMP, FETCH_REPORT_JSON, KUBEJS, ROOT, SOURCES, dump_file, dump_folders, read_json,
)

WHOLE_CLASS_MAX_LINES = 200       # 설계 3단계: 200줄 이하 클래스는 통째로
KUBEJS_TOPLEVEL_MAX_LINES = 120   # 설계 3단계: 이벤트 밖 코드는 120줄 단위
INT64 = (-(2 ** 63), 2 ** 63 - 1)

# 노드 종류·관계 이름은 graph_schema.yaml 에서 읽는다 (새 종류가 와도 코드 수정 없이)
SCHEMA = yaml.safe_load(open(Path(__file__).with_name("graph_schema.yaml"), encoding="utf-8"))
SOURCE_REL_NAMES = SCHEMA["source_relations"]          # 소스 관계 임시 이름
CONNECTOR_PREFIX = SCHEMA["endpoint_labels"]           # 관계 끝점 ID 앞부분 -> 라벨
INDEX_LABELS = set(SCHEMA["index_labels"])             # 색인층. Mod 는 mod.json 이 있을 때만 true


def to_props(rec):
    out = {}
    for k, v in rec.items():
        if v is None:
            continue
        if isinstance(v, (bool, str, float)):
            out[k] = v
        elif isinstance(v, int):
            out[k] = v if INT64[0] <= v <= INT64[1] else str(v)
        elif isinstance(v, list) and _homogeneous(v):
            out[k] = v
        else:
            out[k] = json.dumps(v, ensure_ascii=False)
    return out


def _homogeneous(xs):
    if not xs:
        return True
    kinds = {type(x) for x in xs}
    if kinds <= {str} or kinds <= {bool}:
        return True
    if kinds <= {int, float}:
        return all(INT64[0] <= x <= INT64[1] for x in xs if isinstance(x, int))
    return False


# ------------------------------------------------------------------ 번역
class Lang:
    """lang_en_us 전체. 레코드의 키(description_id, translation_key, 등록 ID)로 찾는다."""

    def __init__(self):
        self.entries = {}
        for f in dump_folders():
            lang = dump_file(f["folder"], "lang_en_us.json")
            if isinstance(lang, dict):
                self.entries.update(lang.get("entries", {}))
        self.keys = sorted(self.entries)

    def _prefix(self, key):
        out = [key] if key in self.entries else []
        i = bisect.bisect_left(self.keys, key + ".")
        while i < len(self.keys) and self.keys[i].startswith(key + "."):
            out.append(self.keys[i])
            i += 1
        return out

    def description(self, rec):
        """이름 키 자체를 뺀, 그 키의 하위 키(툴팁 등)와 description./tooltip.<ns>.<path> 키.
        원본 키와 값을 그대로 {키: 값} 으로 돌려준다."""
        keys = []
        own = []
        for field in ("description_id", "translation_key"):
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


# ------------------------------------------------------------------ 덤프 노드
def dump_nodes():
    """(라벨, 속성, 원본 레코드) 를 낸다."""
    for c in read_json(DUMP / "_shared" / "classes.json"):
        yield "Class", {"node_id": f"class:{c['name']}", **to_props(c), "index": False,
                        "src_file": "_shared/classes.json"}, c
    for f in dump_folders():
        folder = f["folder"]
        if f["kind"] == "shared":
            continue
        src = f"{folder}/"
        mod = dump_file(folder, "mod.json")
        if isinstance(mod, dict) and mod.get("id"):
            yield "Mod", {"node_id": f"mod:{mod['id']}", **to_props(mod), "index": True,
                          "src_file": src + "mod.json"}, mod
        else:
            # mod.json 없는 네임스페이스: 연결점 Mod (node_id 만)
            yield "Mod", {"node_id": f"mod:{folder}", "index": False}, None
        for fname, spec in SCHEMA["node_files"].items():
            for r in dump_file(folder, fname):
                yield spec["label"], {"node_id": f"{spec['prefix']}:{r[spec['key']]}", **to_props(r),
                                      "index": bool(spec["index"]), "src_file": src + fname}, r
        for r in dump_file(folder, "tags.json"):
            yield "Tag", {"node_id": f"tag:{r['registry']}#{r['tag']}", **to_props(r), "index": False,
                          "src_file": src + "tags.json"}, r
        for cf in dump_file(folder, "configs.json"):
            file_rec = {k: v for k, v in cf.items() if k != "entries"}
            # ConfigFile 식별자는 덤프 Config id 의 '#키' 앞부분과 같은 형식
            yield "ConfigFile", {"node_id": f"config:{folder}/{cf['file']}", **to_props(file_rec),
                                 "index": False, "src_file": src + "configs.json"}, file_rec
            for e in cf.get("entries", []):
                yield "Config", {"node_id": e["id"], **to_props(e), "index": False,
                                 "src_file": src + "configs.json"}, e


def dump_relations():
    """relations.json 전체 (중복 제거). 이름·방향·evidence·status 그대로."""
    seen = set()
    files = [DUMP / "_shared" / "relations.json"] + \
            [DUMP / f["folder"] / "relations.json" for f in dump_folders()]
    for p in files:
        if not p.exists():
            continue
        for r in read_json(p):
            key = (r["source"], r["relation"], r["target"])
            if key in seen:
                continue
            seen.add(key)
            yield r


# ------------------------------------------------------------------ 소스
IMPORT_RE = re.compile(r"^\s*import\s+([\w.]+)\s*;", re.M)
LISTENER_RE = re.compile(r"addListener\s*\((?:[^;]*?,\s*)?(?:this|[A-Z][\w$]*)::(\w+)\s*\)")


def resolve_type(simple, imports, package, local_types):
    """'PlayerEvent.Clone' -> 'net.neoforged...PlayerEvent$Clone'. 고르는 규칙과 근거를 같이 돌려준다."""
    head, _, rest = simple.partition(".")
    tail = ("$" + rest.replace(".", "$")) if rest else ""
    if head in imports:
        return imports[head] + tail, "import"
    if head in local_types:
        return local_types[head] + tail, "same_file"
    return f"{package}.{head}{tail}" if package else head + tail, "same_package_assumed"


def code_units(stats):
    """Class(소스) / Method / Event 노드, 소스 관계, 코드 청크를 낸다.
    ("node", 라벨, 속성) / ("rel", 이름, 출발, 도착, 속성) / ("chunk", 청크)"""
    report = read_json(FETCH_REPORT_JSON)
    for m in report["mods"]:
        if m["status"] != "ok":
            continue
        ver = {"mod": m["modId"], "jar": m["jar"], "git_ref": m["resolved"]["ref"],
               "git_commit": m["resolved"]["commit"]}
        for p in sorted((SOURCES / m["modId"]).rglob("*.java")):
            src = p.read_text(encoding="utf-8", errors="replace")
            rel = str(p.relative_to(ROOT)).replace("\\", "/")
            package, tops = java_split.parse(src)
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
            for td in tops:
                yield from _type_units(td, ctx, covered=False, stats=stats)
            yield from _listener_units(ctx, stats)


def _type_units(td, ctx, covered, stats):
    src, line = ctx["src"], (lambda off: java_split.line_of(ctx["src"], off))
    start_l, end_l = line(td.start), line(td.end - 1)
    whole = end_l - start_l + 1 <= WHOLE_CLASS_MAX_LINES
    base = {"node_id": f"class:{td.name}", "src_file": ctx["rel"], "src_start_line": start_l,
            "src_end_line": end_l, **ctx["ver"]}
    if whole:
        text, scope = src[td.start:td.end], "whole_class"
    else:
        decl = src[td.start:td.body_open + 1]
        fields = [src[mb.start:mb.end] for mb in td.members if mb.kind in ("field", "init")]
        text, scope = decl + "\n    " + "\n    ".join(fields) + "\n}", "declaration_and_fields"
    yield ("node", "Class", {**base, "source": text, "source_scope": scope, "index": False})
    if not covered:
        # 바깥 클래스 청크에 이미 들어 있지 않을 때만 청크
        yield ("chunk", {"chunk_id": base["node_id"], "node_ids": [base["node_id"]], "text": text,
                         "source": {"file": ctx["rel"], "start_line": start_l, "end_line": end_l,
                                    "commit": ctx["ver"]["git_commit"]}})
    inner_covered = covered or whole
    seen = Counter()
    for mb in td.members:
        if mb.kind == "type":
            yield from _type_units(mb.type_decl, ctx, inner_covered, stats)
        elif mb.kind in ("method", "constructor"):
            sig = f"{td.name}#{mb.name}({','.join(mb.params)})"
            seen[sig] += 1
            if seen[sig] > 1:
                stats["method_signature_collision"] += 1
                sig += f"~{seen[sig]}"
            mid = f"method:{sig}"
            body = src[mb.start:mb.end]
            s_l, e_l = line(mb.start), line(mb.end - 1)
            yield ("node", "Method", {"node_id": mid, "class_name": td.name, "name": mb.name,
                                      "params": mb.params, "source": body, "src_file": ctx["rel"],
                                      "src_start_line": s_l, "src_end_line": e_l, "index": False,
                                      **ctx["ver"]})
            yield ("rel", SOURCE_REL_NAMES["class_method"], base["node_id"], mid,
                   {"evidence": f"declared in {ctx['rel']}:{s_l}"})
            if not inner_covered:
                yield ("chunk", {"chunk_id": mid, "node_ids": [mid], "text": body,
                                 "source": {"file": ctx["rel"], "start_line": s_l, "end_line": e_l,
                                            "commit": ctx["ver"]["git_commit"]}})
            ctx["methods"].append((mb.name, mb.params, mid))
            header = java_split.mask(body).split("(", 1)[0]
            if "@SubscribeEvent" in header and mb.params:
                yield from _event_units(mid, mb.params[0], ctx, f"@SubscribeEvent at {ctx['rel']}:{s_l}", stats)


def _event_units(mid, param, ctx, evidence, stats):
    fq, how = resolve_type(param, ctx["imports"], ctx["package"], ctx["local"])
    stats[f"event_type_{how}"] += 1
    # Event 노드만 만든다. Method -> Event 관계는 만들지 않음 (사용자 결정: 코드로는 find_usages 로 감)
    yield ("node", "Event", {"node_id": f"event:{fq}", "index": True})


def _listener_units(ctx, stats):
    masked = java_split.mask(ctx["src"])
    for m in LISTENER_RE.finditer(masked):
        cands = [x for x in ctx["methods"] if x[0] == m.group(1) and len(x[1]) == 1]
        if len(cands) != 1:
            stats["addListener_unmatched"] += 1
            continue
        _, params, mid = cands[0]
        ln = java_split.line_of(ctx["src"], m.start())
        yield from _event_units(mid, params[0], ctx, f"addListener at {ctx['rel']}:{ln}", stats)


# ------------------------------------------------------------------ KubeJS
def script_units():
    for p in sorted(KUBEJS.rglob("*.js")):
        rel = str(p.relative_to(KUBEJS.parent)).replace("\\", "/")
        src = p.read_text(encoding="utf-8", errors="replace")
        for piece in kubejs_split.split(src):
            if piece["kind"] == "event":
                windows = [(piece["start_line"], piece["text"])]
            else:
                rows = piece["text"].split("\n")
                windows = [(piece["start_line"] + k, "\n".join(rows[k:k + KUBEJS_TOPLEVEL_MAX_LINES]))
                           for k in range(0, len(rows), KUBEJS_TOPLEVEL_MAX_LINES)]
            for start, text in windows:
                nid = f"script:{rel}:{start}"
                props = {"node_id": nid, "kind": piece["kind"], "source": text, "src_file": rel,
                         "src_start_line": start, "src_end_line": start + text.count("\n"),
                         "index": False}
                if piece["event"]:
                    props["event"] = piece["event"]
                yield props


def unknown_dump_files():
    """graph_schema.yaml 에 없는 덤프 파일 이름 -> 들어 있는 폴더 수 (새 종류가 들어왔는지 알려 주기용)"""
    known = set(SCHEMA["node_files"]) | set(SCHEMA["special_files"])
    found = Counter()
    for f in dump_folders():
        for p in (DUMP / f["folder"]).glob("*.json"):
            if p.name not in known and f["kind"] != "shared":
                found[p.name] += 1
    return dict(found)
