"""Java 소스를 클래스·메서드 단위로 자른다 (외부 파서 없이 중괄호 짝 맞추기).

방법: 주석·문자열을 같은 길이의 공백으로 가린 사본에서 { } ; 위치를 찾고,
잘라낼 때는 원문을 쓴다. 그래서 줄 번호가 원문과 같다.

결과 TypeDecl: 클래스(중첩 포함)마다 이름, 줄 범위, 멤버(필드·메서드·생성자·초기화 블록·중첩 타입)
"""
import re
from dataclasses import dataclass, field

TYPE_RE = re.compile(r"(?:^|[\s;{}])(class|interface|enum|record|@interface)\s+([A-Za-z_$][\w$]*)")
PACKAGE_RE = re.compile(r"^\s*package\s+([\w.]+)\s*;", re.M)


def mask(src):
    """주석, 문자열, 문자 리터럴, 텍스트 블록을 공백으로 바꾼다 (줄바꿈은 유지)."""
    out = list(src)
    i, n = 0, len(src)

    def blank(a, b):
        for k in range(a, b):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        c = src[i]
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            blank(i, j)
            i = j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            blank(i, j)
            i = j
        elif src.startswith('"""', i):
            j = src.find('"""', i + 3)
            j = n if j < 0 else j + 3
            blank(i + 1, j - 1)
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and src[j] != c and src[j] != "\n":
                j += 2 if src[j] == "\\" else 1
            blank(i + 1, min(j, n))
            i = j + 1
        else:
            i += 1
    return "".join(out)


@dataclass
class Member:
    kind: str          # field | method | constructor | init | type
    name: str
    params: list       # 매개변수 타입 (메서드·생성자)
    start: int         # 원문 오프셋 (앞의 주석·어노테이션 포함)
    end: int
    type_decl: "TypeDecl" = None


@dataclass
class TypeDecl:
    name: str          # 패키지 포함, 중첩은 $ 로 연결 (덤프 classes.json 과 같은 형식)
    simple: str
    kind: str
    start: int         # 선언부 시작 (주석 포함)
    body_open: int     # '{' 위치
    end: int           # '}' 다음 위치
    members: list = field(default_factory=list)


def _split_top(s, sep=","):
    """<> () 안이 아닌 sep 로 나눈다."""
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        if ch == sep and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur))
    return parts


def _strip_generics(t):
    while True:
        new = re.sub(r"<[^<>]*>", "", t)
        if new == t:
            return t
        t = new


def param_types(params_src):
    """'final @Nonnull ItemStack stack, int... amounts' -> ['ItemStack', 'int...']"""
    out = []
    for p in _split_top(params_src):
        p = re.sub(r"@[\w.]+(\([^)]*\))?", " ", p)       # 어노테이션 제거
        p = re.sub(r"\bfinal\b", " ", p)
        p = _strip_generics(p).strip()
        if not p:
            continue
        toks = p.replace("...", " ... ").split()
        if not toks:
            continue
        name = toks[-1]
        typ = " ".join(toks[:-1]).replace(" ...", "...").replace(" [", "[").strip()
        # 'String[] arr' / 'String arr[]' 둘 다 처리
        if name.endswith("[]"):
            typ += "[]" * name.count("[]")
        out.append(typ.replace(" ", ""))
    return out


def _header_kind(header):
    """멤버 선언부 문자열(가려진 텍스트)을 보고 종류를 정한다."""
    h = " ".join(header.split())
    if not h:
        return "init", None
    h = _strip_annotations(h).strip()
    if not h:
        return "other", None
    m = TYPE_RE.search(" " + h)
    eq = _top_index(h, "=")
    if m and (eq < 0 or (m.start() < eq)):
        return "type", m
    if eq >= 0:
        return "field", None
    if re.fullmatch(r"static", h):
        return "init", None
    if ")" in h and "(" in h:
        return "method", None
    return "other", None


def _strip_annotations(h):
    """@Foo, @Foo(...) (괄호 중첩 포함) 를 지운다. @interface 는 남긴다."""
    out, i = [], 0
    while i < len(h):
        if h[i] == "@" and not h.startswith("@interface", i):
            j = i + 1
            while j < len(h) and (h[j].isalnum() or h[j] in "_.$"):
                j += 1
            k = j
            while k < len(h) and h[k] == " ":
                k += 1
            if k < len(h) and h[k] == "(":
                depth = 0
                while k < len(h):
                    if h[k] == "(":
                        depth += 1
                    elif h[k] == ")":
                        depth -= 1
                        if depth == 0:
                            break
                    k += 1
                j = k + 1
            out.append(" ")
            i = j
        else:
            out.append(h[i])
            i += 1
    return "".join(out)


def _top_index(s, ch):
    depth = 0
    for i, c in enumerate(s):
        if c in "<([":
            depth += 1
        elif c in ">)]":
            depth -= 1
        elif c == ch and depth == 0:
            # == != <= >= 는 제외
            prev = s[i - 1] if i else ""
            nxt = s[i + 1] if i + 1 < len(s) else ""
            if nxt != "=" and prev not in "=!<>":
                return i
    return -1


def _blank_annotations(h):
    """어노테이션을 같은 길이의 공백으로 바꾼다 (오프셋 유지)."""
    out = list(h)
    for m in re.finditer(r"@(?!interface\b)[\w.$]+", h):
        j = m.end()
        k = j
        while k < len(h) and h[k].isspace():
            k += 1
        if k < len(h) and h[k] == "(":
            depth = 0
            while k < len(h):
                if h[k] == "(":
                    depth += 1
                elif h[k] == ")":
                    depth -= 1
                    if depth == 0:
                        break
                k += 1
            j = k + 1
        for x in range(m.start(), min(j, len(h))):
            if out[x] != "\n":
                out[x] = " "
    return "".join(out)


def _method_name_params(header_masked, header_src):
    """선언부에서 메서드 이름과 매개변수 원문을 뽑는다."""
    h = _blank_annotations(header_masked)
    i = h.find("(")
    if i < 0:
        return None, ""
    m = re.search(r"([A-Za-z_$][\w$]*)\s*$", h[:i])
    depth, j = 0, i
    while j < len(h):
        if h[j] == "(":
            depth += 1
        elif h[j] == ")":
            depth -= 1
            if depth == 0:
                break
        j += 1
    params = _blank_annotations(header_src[i + 1:j]) if j <= len(header_src) else ""
    return (m.group(1) if m else None), params


def parse(src):
    """소스 -> (패키지, 최상위 TypeDecl 목록)"""
    masked = mask(src)
    pm = PACKAGE_RE.search(masked)
    package = pm.group(1) if pm else ""
    tops = []

    def match_brace(pos):
        depth = 0
        for k in range(pos, len(masked)):
            c = masked[k]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return k + 1
        return len(masked)

    def leading_start(seg_start, seg_text_start):
        # 멤버 시작 = 이전 경계 다음의 첫 비공백 (원문 기준: 주석·어노테이션 포함)
        k = seg_start
        while k < seg_text_start and src[k] in " \t\r\n":
            k += 1
        return k

    def parse_body(td, outer_prefix):
        """td 의 본문 { ... } 안의 멤버를 훑는다."""
        k = td.body_open + 1
        seg = k
        end_body = td.end - 1
        first = True
        paren = 0
        while k < end_body:
            c = masked[k]
            if c == "(":
                paren += 1
            elif c == ")":
                paren -= 1
            elif paren > 0 and c == "{":
                # 어노테이션 인자 안의 { } 는 경계가 아니다
                k = match_brace(k)
                continue
            if paren == 0 and (c == ";" or c == "{"):
                header_m = masked[seg:k]
                if td.kind == "enum" and first and c == ";":
                    # enum 상수 목록
                    start = leading_start(seg, k)
                    if header_m.strip():
                        td.members.append(Member("field", "<enum constants>", [], start, k + 1))
                    first = False
                    k += 1
                    seg = k
                    continue
                if c == ";":
                    if header_m.strip():
                        kind, _ = _header_kind(header_m)
                        start = leading_start(seg, k)
                        if kind == "method":   # 추상·인터페이스 메서드
                            name, ps = _method_name_params(header_m, src[seg:k])
                            td.members.append(Member("method", name or "?", param_types(ps), start, k + 1))
                        else:
                            td.members.append(Member("field", _field_name(header_m), [], start, k + 1))
                    k += 1
                    seg = k
                    continue
                # '{'
                kind, tm = _header_kind(header_m)
                close = match_brace(k)
                if td.kind == "enum" and first and kind in ("method", "other", "field") and _looks_enum_const(header_m):
                    # 몸체가 있는 enum 상수: 상수 목록의 일부로 둔다
                    k = close
                    continue
                start = leading_start(seg, k)
                if kind == "field":
                    # 배열·익명 클래스 초기화: ';' 까지가 필드
                    j = close
                    while j < end_body and masked[j] != ";":
                        if masked[j] == "{":
                            j = match_brace(j)
                            continue
                        j += 1
                    td.members.append(Member("field", _field_name(header_m), [], start, j + 1))
                    k = j + 1
                elif kind == "type":
                    simple = tm.group(2)
                    inner = TypeDecl(f"{td.name}${simple}", simple, tm.group(1), start, k, close)
                    parse_body(inner, inner.name)
                    td.members.append(Member("type", simple, [], start, close, inner))
                    k = close
                elif kind == "method":
                    name, ps = _method_name_params(header_m, src[seg:k])
                    mk = "constructor" if name == td.simple else "method"
                    td.members.append(Member(mk, name or "?", param_types(ps), start, close))
                    k = close
                else:
                    # 초기화 블록, 레코드 compact 생성자 등
                    hm = " ".join(header_m.split())
                    if td.kind == "record" and re.search(rf"\b{re.escape(td.simple)}$", hm):
                        td.members.append(Member("constructor", td.simple, ["<compact>"], start, close))
                    else:
                        td.members.append(Member("init", hm or "{}", [], start, close))
                    k = close
                first = False
                seg = k
                continue
            k += 1

    # 최상위 타입 찾기: 깊이 0 에서 타입 선언 뒤의 '{'
    k, seg = 0, 0
    while k < len(masked):
        c = masked[k]
        if c == ";":
            seg = k + 1
        elif c == "{":
            header = masked[seg:k]
            m = TYPE_RE.search(" " + " ".join(header.split()))
            close = match_brace(k)
            if m:
                start = seg
                while start < k and src[start] in " \t\r\n":
                    start += 1
                simple = m.group(2)
                name = f"{package}.{simple}" if package else simple
                td = TypeDecl(name, simple, m.group(1), start, k, close)
                parse_body(td, name)
                tops.append(td)
            k = close
            seg = k
            continue
        elif c == "}":
            seg = k + 1
        k += 1
    return package, tops


def _field_name(header_m):
    h = " ".join(header_m.split())
    eq = _top_index(h, "=")
    if eq >= 0:
        h = h[:eq]
    toks = re.findall(r"[A-Za-z_$][\w$]*", _strip_generics(h))
    return toks[-1] if toks else "?"


def _looks_enum_const(header_m):
    h = " ".join(header_m.split())
    return bool(re.match(r"^(,\s*)?[A-Z_][A-Z0-9_]*\s*(\(.*\))?$", h.split(",")[-1].strip() or h))


def line_of(src, offset):
    return src.count("\n", 0, offset) + 1
