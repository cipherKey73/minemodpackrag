"""모드팩 RAG 서비스 화면 (Streamlit).

실행: .venv\\Scripts\\python.exe -m streamlit run app.py
준비: Neo4j 시작, .env 에 GMS_KEY, python -m service.items (항목 색인)
"""
import time
import traceback

import streamlit as st

from service.common import CFG, STATE_DIR, SetupError, check_key, collection, pack

st.set_page_config(page_title="모드팩 RAG", page_icon="⛏️", layout="wide")
ALL_LABEL = "전체 (모드 지정 안 함)"


def log_error(where):
    """오류 추적은 파일에만 남기고 화면에는 보여 주지 않는다"""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATE_DIR / "errors.log", "a", encoding="utf-8") as f:
        f.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} {where}\n{traceback.format_exc()}\n")


@st.cache_resource
def get_items():
    from service.items import load_items
    return load_items()


@st.cache_resource
def get_graph():
    from service.rag import build
    return build()


def counts():
    out = {}
    for key in ("item_collection", "doc_collection"):
        try:
            col = collection(CFG["chroma"][key])
            out[key] = col.count() if col is not None else 0
        except Exception:
            out[key] = 0
    return out


# ------------------------------------------------------------------ 사이드바: 상태와 항목 선택
problems = []
try:
    p = pack()
    items = get_items()
except SetupError as e:
    st.error(str(e))
    st.stop()
try:
    check_key()
except SetupError as e:
    problems.append(str(e))
n = counts()
if not n["item_collection"]:
    problems.append("항목 색인이 0건입니다. 터미널에서 `python -m service.items` 를 실행해 색인을 만들어 주세요.")

by_label = {ALL_LABEL: None}
by_label.update({f"{it['name']} ({it['modid']})": it for it in items})
with st.sidebar:
    st.title("⛏️ 모드팩 RAG")
    st.caption(f"{p['pack_name']} {p['pack_version']}")
    st.metric("항목(모드) 색인", f"{n['item_collection']:,}건")
    st.metric("수집 문서 조각", f"{n['doc_collection']:,}건")
    st.selectbox("질문할 모드", list(by_label), key="item_label")
    item = by_label[st.session_state["item_label"]]
    if item:
        st.caption(item["description"] or "설명 없음")
    st.caption("마인크래프트 모드팩 정보를 다루며, 판단이 위험한 분야(건강·금융)가 아니므로 면책 안내는 두지 않습니다.")
for msg in problems:
    st.warning(msg)
ready = not problems

chats = st.session_state.setdefault("chats", {})
key = item["id"] if item else "all"
history = chats.setdefault(key, [])   # 모드별로 대화 기록을 따로


def render_sources(turn):
    cited = turn.get("cited", [])
    if not cited:
        st.caption("답변에 인용된 근거가 없습니다.")
    else:
        with st.expander(f"답변에 사용한 근거 {len(cited)}건"):
            for e in cited:
                st.markdown(f"**[근거 {e['n']}] {e['title']}** · `{e['source_type']}`")
                st.caption(f"출처: {e['source']}")
                st.text(e["text"][:1500])
    log = turn.get("collect_log")
    if log:
        with st.expander("문서 수집 기록"):
            st.write("검색어:", ", ".join(log["queries"]))
            if log["cached_queries"]:
                st.write("이미 수집한 검색어 (다시 수집 안 함):", ", ".join(log["cached_queries"]))
            st.write("항목 자체 문서 (항상 색인):", log["own"] or "-")
            st.write("선별된 문서:", log["selected"] or "-")
            st.write("버린 문서:", log["rejected"] or "-")
            st.write(f"새로 색인한 조각: {log['indexed_pieces']}개")
    if turn.get("graph_note"):
        st.caption(turn["graph_note"])


def run(question, mode="qa"):
    """그래프 실행. 진행 상태를 status 영역에 보여 준다"""
    with st.status("처리 중...", expanded=True) as status:
        def progress(msg):
            status.update(label=msg)
            st.write(msg)
        try:
            out = get_graph().invoke({"question": question, "item": item, "mode": mode},
                                     config={"configurable": {"progress": progress}})
        except SetupError as e:
            status.update(label="준비가 필요합니다", state="error")
            st.warning(str(e))
            return None
        except Exception:
            log_error("run")
            status.update(label="오류", state="error")
            st.error("처리 중 오류가 발생했습니다. Neo4j·네트워크 상태를 확인한 뒤 다시 시도해 주세요.")
            return None
        log = out.get("collect_log") or {}
        got = (log.get("own") or []) + (log.get("selected") or [])
        status.update(label=f"완료 · 수집 문서 {len(got)}건" + (f": {', '.join(got[:5])}" if got else ""),
                      state="complete", expanded=False)
    return {"role": "assistant", "content": out.get("answer", ""), "cited": out.get("cited", []),
            "collect_log": log, "graph_note": out.get("graph_note", "")}


tab_qa, tab_explore, tab_guide = st.tabs(["💬 질의응답", "🔎 조건으로 모드 찾기", "📘 모드 입문 가이드"])

with tab_qa:
    st.subheader(f"{item['name'] if item else '전체 모드팩'}에 대해 질문하기")
    for turn in history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn["role"] == "assistant":
                render_sources(turn)
    q = st.chat_input("질문을 입력하세요", disabled=not ready)
    if q:
        history.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            turn = run(q)
            if turn:
                st.markdown(turn["content"])
                render_sources(turn)
                history.append(turn)


def pick(label):
    st.session_state["item_label"] = label


with tab_explore:
    st.subheader("조건으로 모드 찾기")
    cond = st.text_input("원하는 모드의 조건", placeholder="예: 전기를 저장하고 옮기는 기술 모드", disabled=not ready)
    if st.button("찾기", disabled=not ready or not cond):
        with st.spinner("항목 색인에서 후보를 찾고 조건에 맞는 것만 고르는 중..."):
            try:
                from service.explore import explore
                st.session_state["explore"] = explore(cond)
            except SetupError as e:
                st.warning(str(e))
            except Exception:
                log_error("explore")
                st.error("탐색 중 오류가 발생했습니다. 다시 시도해 주세요.")
    res = st.session_state.get("explore")
    if res:
        st.caption(f"후보 {res['candidates']}개 중 조건에 맞는 모드 {len(res['matches'])}개")
        if not res["matches"]:
            st.info("조건에 맞는 모드를 찾지 못했습니다. 조건을 바꿔 보세요.")
        cols = st.columns(3)
        labels = {it["id"]: lab for lab, it in by_label.items() if it}
        for i, m in enumerate(res["matches"]):
            with cols[i % 3].container(border=True):
                st.markdown(f"**{m['name']}**")
                st.caption(m["reason"])
                st.button("이 모드로 질문하기", key=f"pick_{m['id']}", on_click=pick, args=(labels.get(m["id"], ALL_LABEL),))
        st.caption("버튼을 누르면 왼쪽에서 그 모드가 선택됩니다. 💬 질의응답 탭에서 이어서 질문하세요.")

with tab_guide:
    st.subheader("모드 입문 가이드")
    st.caption("선택한 모드의 퀘스트·가이드 문서만 근거로, 처음 시작하는 순서를 정리합니다.")
    if not item:
        st.info("왼쪽에서 모드를 먼저 고르세요.")
    elif st.button("입문 가이드 만들기", disabled=not ready):
        question = f"{item['name']} 모드를 처음 시작할 때 무엇부터 하면 되나요? 단계별로 알려 주세요."
        turn = run(question, mode="guide")
        if turn:
            st.markdown(turn["content"])
            render_sources(turn)
            history += [{"role": "user", "content": question}, turn]
