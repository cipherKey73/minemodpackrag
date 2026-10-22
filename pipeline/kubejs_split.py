"""KubeJS 스크립트를 이벤트 블록 단위로 자른다.

이벤트 블록: `ServerEvents.recipes(...)`, `StartupEvents.registry(...)` 처럼
`XxxEvents.이름(` 으로 시작해 짝 맞는 `)` 로 끝나는 호출 하나.
이벤트 밖의 코드(상수·도우미 함수)는 연속 구간마다 "toplevel" 조각으로 남긴다.
"""
import re

EVENT_RE = re.compile(r"\b([A-Z]\w*Events)\.(\w+)\s*\(")


def mask(src):
    """주석·문자열·템플릿 문자열을 공백으로 가린다 (줄바꿈 유지)."""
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
        elif c in "\"'`":
            j = i + 1
            while j < n and src[j] != c and (c == "`" or src[j] != "\n"):
                j += 2 if src[j] == "\\" else 1
            blank(i + 1, min(j, n))
            i = j + 1
        else:
            i += 1
    return "".join(out)


def _match_paren(masked, pos):
    depth = 0
    for k in range(pos, len(masked)):
        if masked[k] in "([{":
            depth += 1
        elif masked[k] in ")]}":
            depth -= 1
            if depth == 0:
                return k + 1
    return len(masked)


def split(src):
    """-> [{kind, event, start_line, end_line, text}]"""
    masked = mask(src)
    spans = []
    for m in EVENT_RE.finditer(masked):
        if any(a <= m.start() < b for a, b, _ in spans):
            continue  # 다른 이벤트 블록 안
        end = _match_paren(masked, m.end() - 1)
        while end < len(masked) and masked[end] in " \t;":
            end += 1
        start = masked.rfind("\n", 0, m.start()) + 1
        # 같은 줄 앞쪽의 `event` 변수 대입 등은 포함, 앞 줄 주석도 붙인다
        start = _with_leading_comments(src, start)
        spans.append((start, end, f"{m.group(1)}.{m.group(2)}"))

    pieces, cur = [], 0
    for a, b, ev in spans:
        a = max(a, cur)
        if src[cur:a].strip():
            pieces.append(("toplevel", None, cur, a))
        pieces.append(("event", ev, a, b))
        cur = b
    if src[cur:].strip():
        pieces.append(("toplevel", None, cur, len(src)))

    out = []
    for kind, ev, a, b in pieces:
        # 앞뒤 빈 줄은 줄 번호 계산에서 뺀다
        while a < b and src[a] in " \t\r\n":
            a += 1
        text = src[a:b].rstrip()
        out.append({
            "kind": kind, "event": ev,
            "start_line": src.count("\n", 0, a) + 1,
            "end_line": src.count("\n", 0, a + len(text)) + 1,
            "text": text,
        })
    return out


def _with_leading_comments(src, line_start):
    """바로 위 줄들이 // 주석이면 블록 시작을 그 위로 올린다."""
    start = line_start
    while start > 0:
        prev = src.rfind("\n", 0, start - 1) + 1
        line = src[prev:start].strip()
        if line.startswith("//"):
            start = prev
        else:
            break
    return start
