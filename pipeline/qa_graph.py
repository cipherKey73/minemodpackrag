"""질문 처리 그래프 (LangGraph) 를 다른 곳(화면 app.py, service/)에서 쓰는 입구.

    from pipeline.qa_graph import build_graph
    graph = build_graph()                       # 청크·벡터·모델·이름 사전을 한 번 불러 컴파일 (수십 초)
    out = graph.invoke({"question": "...", "ui_mod": None})["result"]
    for step in graph.stream({"question": "..."}, stream_mode="updates"): ...   # 노드별 진행

result: answer, evidence_ids, collected(id -> {text, node_ids, kind}), stages, log
        되묻기면 ask, 목록형이면 type="list" 와 answer
노드: prepare -> resolve -> (ask_back | entry) -> (list_tools | list_code | vector_only | walk)
      -> evidence -> code -> answer.  실제 구현은 pipeline/qa_v2.py 의 build_graph.
질문 준비 캐시 경로: 환경 변수 QA_PREP_CACHE (import 전에 설정)
"""
from pipeline import qa_v2


def build_graph():
    chunks, llm, model, N = qa_v2.setup()
    return qa_v2.build_graph(chunks, llm, model, N)
