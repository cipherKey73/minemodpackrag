"""RAG 서비스 RAG 파이프라인 (LangGraph): collect -> retrieve -> generate.

- collect  : 외부 문서 수집·색인 (프롬프트 1·2, service/collect.py)
- retrieve : 근거 검색·병합. 선택 항목의 메타데이터 청크는 검색 없이 항상 넣고,
             documents 컬렉션은 그 항목으로 범위를 좁혀 유사도 검색 (Top-k = config retrieve.top_k_docs),
             그래프 검색(채점 스레드 LangGraph) 근거를 합친 뒤 중복을 뺀다
- generate : 프롬프트 3 으로 답변. 근거마다 [근거 n] 번호와 출처 유형을 붙이고, 인용된 근거만 돌려준다

진행 상태는 config={"configurable": {"progress": 함수}} 로 받는다.
그래프 구조 출력 (검증 4.3): python -m service.rag --draw
"""
import re
import sys
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from service.collect import ALL, collect
from service.common import CFG, collection, embed_query, llm_json, pack
from service.graph_search import graph_evidence

CITE = re.compile(r"\[근거\s*([\d,\s]+)\]")
DUMP_SOURCE = "게임 덤프 (런타임 추출 데이터)"


class State(TypedDict, total=False):
    question: str
    item: Any            # 선택한 항목 dict (service.items.load_items 의 한 줄) 또는 None
    mode: str            # "qa" | "guide" (도메인 특화: 모드 입문 가이드)
    collect_log: dict
    evidence: list       # [{n, key, title, source, source_type, text}]
    graph_note: str
    ask: str
    list_answer: str
    answer: str
    cited: list          # 답변에 인용된 근거만


def _progress(config):
    return (config or {}).get("configurable", {}).get("progress") or (lambda msg: None)


# ------------------------------------------------------------------ collect
def collect_node(state: State, config=None):
    log = collect(state.get("item"), state["question"], _progress(config))
    return {"collect_log": log}


# ------------------------------------------------------------------ retrieve
def _graph_meta(c):
    kind, cid = c["kind"], c["id"]
    if kind == "GuideEntry":
        mod_key, _, path = cid.removeprefix("guide:").partition("/")
        return cid.split("/")[-1], f"{mod_key} jar 안 {path}", "외부 문서(가이드)"
    if kind in ("Quest", "Chapter"):
        return c["text"].split("\n", 1)[0], f"FTB Quests 퀘스트 파일 {cid}", "외부 문서(퀘스트)"
    if kind == "code":
        return cid, f"모드 소스 코드 {cid}", "소스 코드"
    if kind == "Mod":
        return cid, f"{DUMP_SOURCE} mod.json", "항목 메타데이터"
    return f"{kind} {cid}", DUMP_SOURCE, "게임 데이터(그래프)"


def retrieve_node(state: State, config=None):
    progress = _progress(config)
    item, q = state.get("item"), state["question"]
    ev, seen = [], set()

    def add(key, title, source, stype, text):
        if key in seen or text in seen:
            return
        seen.update([key, text])
        ev.append({"n": len(ev) + 1, "key": key, "title": title, "source": source, "source_type": stype,
                   "text": text})

    # 1. 선택 항목의 메타데이터 청크: 검색 없이 항상
    if item:
        add(item["id"], f"{item['name']} (모드 정보)", f"{DUMP_SOURCE} mod.json ({item['modid']})",
            "항목 메타데이터", item["text"])
    # 2. 문서 컬렉션: 그 항목으로 좁혀 유사도 검색
    progress("문서 컬렉션에서 근거 찾는 중")
    col = collection(CFG["chroma"]["doc_collection"])
    if col is not None and col.count():
        res = col.query(query_embeddings=[embed_query(q).tolist()], n_results=CFG["retrieve"]["top_k_docs"],
                        where={"item_id": item["id"] if item else ALL})
        for cid, text, meta in zip(res["ids"][0], res["documents"][0], res["metadatas"][0]):
            add(meta["doc_id"] if meta.get("seq", 0) == 0 else cid, meta["title"], meta["source"],
                meta["source_type"], text)
    # 3. 그래프 검색 근거 (같은 원본 문서는 한 번만)
    g = graph_evidence(q, item["modid"] if item else None, progress)
    for c in g["chunks"]:
        title, source, stype = _graph_meta(c)
        add(c["id"], title, source, stype, c["text"])
    return {"evidence": ev, "graph_note": g["note"], "ask": g["ask"], "list_answer": g["list_answer"]}


# ------------------------------------------------------------------ generate
PROMPT3 = """너는 마인크래프트 모드팩 {pack} 의 전문가다. 아래 근거만 사용해서 질문에 답한다.
- 근거는 "[근거 n] (출처 유형) 제목" 으로 시작한다. 답변의 주요 주장마다 그 주장이 나온 근거 번호를 [근거 n] 형식으로 붙인다.
- 근거에 없는 내용은 추측하지 않는다. 근거로 확인되지 않으면 "문서에서 확인되지 않습니다" 라고 쓰고 이유를 짧게 적는다.
- 레시피·설정값 같은 게임 덤프 데이터의 숫자는 그대로 옮긴다. 모드의 동작·공식·수치는 상식으로 채우지 않는다.
- 질문과 같은 언어로 답한다. 게임 안 이름은 영어 원문을 함께 적는다.
{extra}
JSON 으로만 답한다: {{"answer": "..."}}"""
GUIDE_EXTRA = ("- 이번 요청은 '모드 입문 가이드' 다. 처음 시작하는 사람이 따라 할 순서를 번호 목록으로 쓴다. "
               "순서와 각 단계는 근거(퀘스트·가이드)에 나온 것만 쓴다.")


def generate_node(state: State, config=None):
    if state.get("ask"):          # 그래프가 이름·모드를 되물었다 (같은 이름이 여러 모드에 있음 등)
        return {"answer": state["ask"], "cited": []}
    if state.get("list_answer"):  # 목록형 질문: 그래프의 목록 노드가 만든 답을 그대로
        return {"answer": state["list_answer"], "cited": []}
    _progress(config)("답변 생성 중 (프롬프트 3)")
    ev = state.get("evidence", [])
    if not ev:
        return {"answer": "검색된 근거가 없어 답할 수 없습니다. 문서에서 확인되지 않습니다.", "cited": []}
    body = "\n\n".join(f"[근거 {e['n']}] ({e['source_type']}) {e['title']}\n{e['text']}" for e in ev)
    p = pack()
    system = PROMPT3.format(pack=f"{p['pack_name']} {p['pack_version']}",
                            extra=GUIDE_EXTRA if state.get("mode") == "guide" else "")
    out = llm_json(system, f"질문: {state['question']}\n\n근거:\n{body}")
    answer = str(out.get("answer", "")).strip()
    nums = {int(n) for g in CITE.findall(answer) for n in g.split(",") if n.strip().isdigit()}
    return {"answer": answer, "cited": [e for e in ev if e["n"] in nums]}


def build():
    g = StateGraph(State)
    g.add_node("collect", collect_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("generate", generate_node)
    g.add_edge(START, "collect")
    g.add_edge("collect", "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)
    return g.compile()


if __name__ == "__main__":
    if "--draw" in sys.argv:
        print(build().get_graph().draw_mermaid())
