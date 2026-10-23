"""그래프 검색 근거: 채점 스레드의 LangGraph 그래프(pipeline/qa_graph.py)를 검색 단계까지만 돌린다.

그 그래프: prepare -> resolve -> (ask_back | entry) -> (list_tools | walk ...) -> evidence -> code -> answer.
여기서는 code 노드(코드 도구로 근거 보강)까지 받고 멈춘다. 답변은 RAG 서비스의 generate 단계(프롬프트 3,
[근거 n] 표기)가 만든다. 되묻기(ask_back)와 목록형(list_tools)은 그 노드의 결과를 그대로 쓴다.
질문 준비 캐시는 채점 캐시와 섞이지 않게 data/service/prep_cache.json (환경 변수 QA_PREP_CACHE).

돌려주는 값: {"chunks": [{"id", "kind", "text", "node_ids"}], "ask": 되묻기 문장 또는 "", "list_answer": 목록 답 또는 "",
            "note": 안내}
"""
import os

from service.common import CFG, PACK_PATH, STATE_DIR, short

_GRAPH = None
STOP_AFTER = "code"


def _graph():
    global _GRAPH
    if _GRAPH is None:
        os.environ.setdefault("QA_PREP_CACHE", str(STATE_DIR / "prep_cache.json"))
        os.environ.setdefault("PACK_YAML", str(PACK_PATH))
        from pipeline.qa_graph import build_graph
        _GRAPH = build_graph()
    return _GRAPH


NODE_LABEL = {"prepare": "질문 준비", "resolve": "이름·모드 찾기", "ask_back": "되묻기", "entry": "입구 찾기",
              "list_tools": "목록 만들기", "walk": "그래프 따라가기", "evidence": "근거 고르기", "code": "코드 확인"}


def graph_evidence(question, ui_mod=None, progress=lambda msg: None):
    if not CFG["retrieve"].get("use_graph", True):
        return {"chunks": [], "ask": "", "list_answer": "", "note": "그래프 검색 꺼짐 (service/config.yaml)"}
    progress("그래프 검색 준비 중 (처음 한 번은 수십 초)")
    g = _graph()
    collected, result = {}, {}
    for update in g.stream({"question": question, "ui_mod": ui_mod}, stream_mode="updates"):
        for node, out in update.items():
            progress(f"그래프 검색: {NODE_LABEL.get(node, node)}")
            out = out or {}
            if "collected" in out:
                collected = out["collected"]
            if "result" in out:
                result = out["result"]
        if STOP_AFTER in update or result:
            break   # 그래프의 answer 노드는 돌리지 않는다
    chunks = [{"id": short(k), "kind": c.get("kind", ""), "text": c["text"],
               "node_ids": [short(n) for n in c.get("node_ids", [])]}
              for k, c in collected.items()][:CFG["retrieve"]["max_graph_chunks"]]
    return {"chunks": chunks, "ask": result.get("ask", ""),
            "list_answer": result.get("answer", "") if result.get("type") == "list" else "", "note": ""}
