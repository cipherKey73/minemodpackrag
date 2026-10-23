"""퀘스트·가이드를 일반 문서 RAG 처럼 의미 단위로 자른다 (사용자 결정 2026-10-23).

- 입력 글은 본문 문장만: 퀘스트 제목·부제·설명, 가이드 페이지 title·text, Markdown 본문.
  화면 정보(좌표, 모양, 아이콘, 텍스처)는 넣지 않는다. 아이템 ID 는 덤프 name_en 을 붙여 남긴다.
- 서식 코드(&d, §a, $(p), <ItemImage/> 등)는 임베딩 입력에서만 지운다. 노드의 원문은 그대로.
- 경계는 문서 구조(퀘스트 하나, 가이드 섹션 제목·페이지)와 길이(TARGET_CHARS)로만 정한다. LLM 을 쓰지 않는다.
- 조각마다 머리말: "모드 > 책 > 분류 > 항목 > 섹션" 또는 "Quests > 챕터 > 퀘스트". 이름은 전부 원본 필드에서.
- 가이드는 덤프 언어(en_us) 파일만. 다른 언어 번역 파일은 청크를 만들지 않는다.
"""
import json
import re

TARGET_CHARS = 1600      # 조각 목표 길이 (약 400토큰). 짧은 페이지·섹션은 이 길이까지 묶는다
OTHER_LANG = re.compile(r"(?:^|/)(?:_?[a-z]{2}_[a-z]{2})(?:/|\.json$|\.md$)")
MC_CODES = re.compile(r"[&§][0-9a-fk-or]", re.I)
PATCHOULI_BREAK = re.compile(r"\$\((?:br2?|p)\)")
PATCHOULI_CODE = re.compile(r"\$\([^)]*\)")
TAG = re.compile(r"</?[A-Za-z][^<>]*?/?>")
MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
TEXT_KEYS = ("title", "title1", "title2", "heading", "header", "name", "text", "description", "subtitle",
             "link_text", "multiblock_name")
REF_KEYS = ("recipe", "recipe2", "recipe_id_1", "recipe_id_2", "item", "items", "entity", "multiblock_id")


def is_other_language(path):
    p = path.lower()
    return bool(OTHER_LANG.search(p)) and "en_us" not in p


def clean(s):
    s = PATCHOULI_BREAK.sub("\n", s)
    s = PATCHOULI_CODE.sub("", s)
    s = MC_CODES.sub("", s)
    s = MD_IMAGE.sub("", s)
    s = MD_LINK.sub(r"\1", s)
    s = TAG.sub("", s)
    s = re.sub(r"[ \t]+\n", "\n", s.replace("\r", ""))
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def pack(parts, limit=TARGET_CHARS):
    """구조 단위들을 순서대로 limit 까지 묶는다. 한 단위가 너무 길면 문단, 그래도 길면 줄 단위로"""
    units = []
    for p in parts:
        if len(p) <= limit:
            units.append(p)
            continue
        for para in re.split(r"\n\s*\n", p):
            units += [para] if len(para) <= limit else [ln for ln in para.split("\n") if ln.strip()]
    out, cur = [], ""
    for u in (x.strip() for x in units):
        if not u:
            continue
        if cur and len(cur) + len(u) + 2 > limit:
            out.append(cur)
            cur = ""
        cur = u if not cur else cur + "\n\n" + u
    if cur:
        out.append(cur)
    return out


class Names:
    """ID -> 덤프 표시 이름 (Item·Block name_en, 그 밖은 lang 의 entity./effect. 키)"""

    def __init__(self, g, lang):
        self.names = {}
        for nid, (labels, props) in g.nodes.items():
            if ("Item" in labels or "Block" in labels) and props.get("name_en"):
                self.names.setdefault(props["id"], props["name_en"])
        self.lang = lang

    def __call__(self, rid):
        if not isinstance(rid, str):
            return str(rid)
        rid = rid.split("{", 1)[0].strip()
        n = self.names.get(rid)
        if not n and ":" in rid:
            ns, path = rid.split(":", 1)
            n = self.lang.entries.get(f"entity.{ns}.{path}")
        return f"{n} ({rid})" if n else rid


# ------------------------------------------------------------------ 퀘스트
def _lang_text(v):
    if isinstance(v, list):
        return "\n".join(clean(x) for x in v if isinstance(x, str))
    return clean(v) if isinstance(v, str) else ""


def _task_line(t, name):
    typ = t.get("type", "")
    if isinstance(t.get("item"), (dict, str)):
        item = t["item"]
        iid = item.get("id") if isinstance(item, dict) else item
        cnt = (item.get("count") if isinstance(item, dict) else None) or t.get("count") or 1
        return f"{typ}: {name(iid)} x{cnt}"
    for k in ("entity", "fluid", "structure", "dimension", "advancement", "stat", "observe", "title"):
        if t.get(k):
            return f"{typ}: {name(t[k]) if k in ('entity', 'fluid') else t[k]}" + (f" x{t['value']}" if t.get("value") else "")
    return typ


def quest_docs(quests, chapters, name):
    """퀘스트 하나 = 한 조각. 챕터 = 퀘스트 제목 목차 조각"""
    title = {q["id"]: _lang_text(q["lang"].get("title")) for q in quests}
    ch_title = {c["id"]: _lang_text(c["lang"].get("title")) or c["filename"] for c in chapters}
    for q in quests:
        raw = q.get("raw") or {}
        ch = ch_title.get(q["chapter_id"], q["chapter_file"])
        head = f"Quests > {ch} > {title[q['id']] or q['id']}\n"
        lines = [title[q["id"]], _lang_text(q["lang"].get("subtitle")), _lang_text(q["lang"].get("quest_desc"))]
        tasks = [_task_line(t, name) for t in raw.get("tasks", [])]
        rewards = [_task_line(r, name) for r in raw.get("rewards", []) if r.get("type") != "currency"]
        deps = [title.get(d) or d for d in raw.get("dependencies", [])]
        if tasks:
            lines.append("Tasks: " + "; ".join(tasks))
        if rewards:
            lines.append("Rewards: " + "; ".join(rewards))
        if deps:
            lines.append("Requires: " + "; ".join(deps))
        body = "\n".join(x for x in lines if x)
        for i, piece in enumerate(pack([body])):
            yield q["id"], i, head + piece
    for c in chapters:
        head = f"Quests > {ch_title[c['id']]}\n"
        listing = "Quests in this chapter: " + "; ".join(title.get(i) or i for i in c.get("quest_ids", []))
        for i, piece in enumerate(pack([listing])):
            yield c["id"], i, head + piece


# ------------------------------------------------------------------ 가이드
def _page_text(pg, name):
    """페이지(또는 그 안의 부품) -> 본문 글. 그림·배치 정보는 버리고 참조 ID 는 이름과 함께"""
    if isinstance(pg, str):
        return clean(pg)
    if isinstance(pg, list):
        return "\n".join(x for x in (_page_text(p, name) for p in pg) if x)
    if not isinstance(pg, dict):
        return ""
    out = []
    for k in TEXT_KEYS:
        if isinstance(pg.get(k), str) and pg[k].strip():
            out.append(clean(pg[k]))
    refs = []
    for k in REF_KEYS:
        v = pg.get(k)
        vals = v if isinstance(v, list) else re.split(r"[,;]", v) if isinstance(v, str) else []
        refs += [name(x.strip()) for x in vals if isinstance(x, str) and ":" in x]
    typ = pg.get("type") or pg.get("template") or ""
    if refs:
        out.append(f"[{typ.split(':')[-1]}] " + ", ".join(refs))
    for k in ("components", "pages"):
        if isinstance(pg.get(k), list):
            out.append(_page_text(pg[k], name))
    return "\n".join(x for x in out if x)


def _frontmatter(text):
    m = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n?", text, re.S)
    if not m:
        return {}, text
    import yaml
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError:
        meta = {}
    return (meta if isinstance(meta, dict) else {}), text[m.end():]


def guide_docs(rec, lang_entries, mod_name, book_names, name):
    """가이드 파일 하나 -> [(머리말, 본문 조각)]. 다른 언어 파일은 []"""
    path = rec["path"]
    if is_other_language(path):
        return []
    parts_path = path.split("/")
    book = book_names.get(_book_key(path)) or _book_key(path)[1].split("/")[-1]   # book.json 이 없으면 책 폴더 이름
    crumbs = [mod_name, book]
    if rec.get("text") is not None:
        meta, body = _frontmatter(rec["text"])
        nav = meta.get("navigation") if isinstance(meta.get("navigation"), dict) else {}
        title = nav.get("title") or meta.get("title") or parts_path[-1].rsplit(".", 1)[0]
        sections = re.split(r"(?m)^(?=#{1,3} )", body)
        docs = []
        for sec in sections:
            m = re.match(r"#{1,3} (.*)", sec)
            sec_title = clean(m.group(1)) if m else ""
            text = clean(sec[m.end():] if m else sec)
            for piece in pack([text]):
                docs.append((sec_title, piece))
        merged = _merge_small(docs)
        return [(" > ".join(x for x in crumbs + [title, st] if x) + "\n", body_) for st, body_ in merged]
    js = rec.get("json")
    if not isinstance(js, dict):
        return []
    js = _resolve(js, lang_entries, rec.get("lang") or {})
    title = clean(js.get("name") or js.get("title") or "") if isinstance(js.get("name") or js.get("title"), str) \
        else parts_path[-1].rsplit(".", 1)[0]
    category = js.get("category") if isinstance(js.get("category"), str) else ""
    category = book_names.get(("category", _book_key(path), category.split(":")[-1].split("/")[-1])) or category
    head = " > ".join(x for x in crumbs + [category, title] if x) + "\n"
    texts = []
    if isinstance(js.get("description"), str):
        texts.append(clean(js["description"]))
    if isinstance(js.get("landing_text"), str):
        texts.append(clean(js["landing_text"]))
    for pg in js.get("pages") or []:
        t = _page_text(pg, name)
        if t:
            texts.append(t)
    if not texts and isinstance(js.get("entries"), list):   # 분류 파일: 항목 목록이 목차
        texts.append("Entries: " + ", ".join(str(e) for e in js["entries"]))
    return [(head, p) for p in pack(texts)]


def _merge_small(docs):
    """같은 문서 안의 짧은 섹션을 이어 붙인다 (섹션 제목은 본문 앞에 남긴다)"""
    out = []
    for st, body in docs:
        piece = (f"{st}\n{body}" if st else body).strip()
        if out and len(out[-1][1]) + len(piece) + 2 <= TARGET_CHARS:
            out[-1] = (out[-1][0], out[-1][1] + "\n\n" + piece)
        else:
            out.append((st, piece))
    return out


def _resolve(obj, lang, extra):
    if isinstance(obj, str):
        return extra.get(obj) or lang.get(obj) or obj
    if isinstance(obj, list):
        return [_resolve(x, lang, extra) for x in obj]
    if isinstance(obj, dict):
        return {k: _resolve(v, lang, extra) for k, v in obj.items()}
    return obj


def _book_key(path):
    """가이드 파일 경로 -> 책 폴더 (같은 책의 book.json·categories 와 맞추는 열쇠)"""
    p = path.split("/")
    for marker in ("patchouli_books", "books"):
        if marker in p:
            i = p.index(marker)
            return (p[1], "books/" + p[i + 1]) if i + 1 < len(p) - 1 else (p[1], "books")
    return (p[1], p[2])   # ae2guide, mi_guidebook 처럼 책 폴더가 바로 오는 경우


def book_name_table(records, lang_entries):
    """book.json 의 name, categories/*.json 의 name -> 머리말 이름 (원본 필드)"""
    out = {}
    for r in records:
        js = r.get("json")
        if not isinstance(js, dict) or not isinstance(js.get("name"), str):
            continue
        name = clean(_resolve(js["name"], lang_entries, r.get("lang") or {}))
        if r["path"].endswith("/book.json"):
            out[_book_key(r["path"])] = name
        elif "/categories/" in r["path"]:
            out[("category", _book_key(r["path"]), r["path"].rsplit("/", 1)[-1].rsplit(".", 1)[0])] = name
    return out
