# RAG 파이프라인 설계문서

대상: FTB Skies 2: Aero 1.13.0 (팩 정보는 `data/pack.yaml`).

## 1. 도메인과 항목

| 결정 | 내용 | 이유 |
|---|---|---|
| 항목 | 모드 (덤프 `mod.json` 레코드 524건) | 모드 선택이 질문 범위를 정하는 규칙이고, 100건 이상 |
| 항목 텍스트 | `mod.json` 레코드 그대로 (ID·이름·버전·설명·파일·의존성) | LLM 이 만든 요약을 구축 데이터에 넣지 않는다 |
| 외부 문서 | 모드 JAR 안 인게임 가이드 3,206 조각, 팩 퀘스트 1,613개 | 의 "제공된 문서 묶음" 방식. 온라인 수집은 하지 않음 |
| 위험 도메인 | 아님 → 면책 문구 없음 | |

## 2. 저장 구조

| 저장 | 컬렉션·내용 | 메타데이터 / 식별자 |
|---|---|---|
| Chroma `data/chroma` | `item_meta`: 모드 1건 = 1청크 | ID `mod:<modid>` (다시 색인해도 덮어쓰기), modid·name·version·source_type·source |
| | `documents`: 질문할 때 수집한 문서 조각 | ID `항목ID:문서ID:순번`, item_id·doc_id·seq·title·source(JAR 이름+경로 / 퀘스트 ID)·source_type·related_mods·query·collected_at·chunk_size·chunk_overlap |
| | `graph_entry`: 그래프 검색 입구 청크 (채점 파이프라인) | 청크 ID |
| Neo4j | 덤프 레코드 노드·관계, 소스 클래스·메서드 | 노드 ID 앞에 팩 키 |
| `data/build_v2/emb_cache` | 청크 내용 해시 → 벡터 | 같은 내용은 재임베딩 없음 |

임베딩: Qwen3-Embedding-0.6B (로컬). 질문·새 조각은 CPU 로 계산 (GPU 메모리 초과 방지).
`documents` 는 같은 문서를 여러 모드에서 수집해도 ID 에 항목 ID 가 들어가 서로 덮어쓰지 않는다.

## 3. 처리 흐름 (LangGraph, `service/rag.py`)

```mermaid
graph LR
  S((시작)) --> C[collect]
  C --> R[retrieve]
  R --> G[generate]
  G --> E((끝))
```

| 노드 | 하는 일 | 설계 |
|---|---|---|
| collect | 프롬프트 1 로 검색어 추출 (선택 모드 이름은 항상 포함) → 검색어마다 문서 묶음 벡터 검색 (후보 8개) → 프롬프트 2 로 선별 (모드 자체 문서 2개는 선별 없이) → 1000자/200자 분할 → `documents` 색인. 같은 질문·같은 검색어는 다시 수집하지 않음 (`data/service/collect_cache.json`) |, |
| retrieve | 선택 모드 메타데이터 청크 (검색 없이 항상) + `documents` 를 그 모드로 좁혀 유사도 Top-k(6) + 그래프 검색 근거 (최대 30) → 같은 원본·같은 텍스트 중복 제거 → 근거 번호 | |
| generate | 프롬프트 3: 근거만 사용, 주장마다 `[근거 n]`, 근거 없으면 "문서에서 확인되지 않습니다". 답변에서 인용 번호를 찾아 인용된 근거만 돌려줌 |, |

그래프 검색(`pipeline/qa_graph.py`, 별도 LangGraph): prepare(질문 준비) → resolve(이름·모드) → ask_back(되묻기) | entry(입구) → list_tools(목록형) | walk(그래프 따라가기) → evidence(근거 고르기) → code(소스 코드 확인). retrieve 는 code 노드까지만 돌리고 답변은 generate 가 만든다.

## 4. 프롬프트

| 프롬프트 | 역할 | 출력 |
|---|---|---|
| 1 검색어 추출 (`service/collect.py` PROMPT1) | 모드팩 전문가·가이드 작성자. 영어 짧은 검색어, 최대 4개, 답하지 않음 | `{"queries": [...]}` |
| 2 후보 선별 (PROMPT2) | 모드팩 전문가. 제목·관련 모드·본문 앞 300자만 보고 고름 (본문 전체를 받기 전에 버려 비용을 줄임) | `{"selected": [번호]}` |
| 3 답변 생성 (`service/rag.py` PROMPT3) | 근거만 사용, `[근거 n]`, 덤프 숫자 그대로, 모드 동작·수치를 상식으로 채우지 않음, 질문 언어로 | `{"answer": "..."}` |
| 조건 탐색 (`service/explore.py`) | 후보 모드 메타데이터만 보고 조건에 맞는 것만, 이유는 메타데이터 인용 | `{"matches": [{id, reason}]}` |

## 5. 검색 설정 (`service/config.yaml`)

| 값 | 기본 | 바꾸면 |
|---|---|---|
| documents.chunk_size / chunk_overlap | 1000 / 200 | `python -m service.collect --reindex` 로 수집한 문서를 다시 나눠 조각 수 비교 |
| retrieve.top_k_docs | 6 | 문서 근거 수 |
| retrieve.max_graph_chunks | 30 | 그래프 근거 수 |
| collect.max_queries / candidates_per_query / own_docs | 4 / 8 / 2 | 수집 범위 |
| explore.candidates | 20 | 조건 탐색 후보 수 |

검색 방식은 유사도(코사인) 검색. MMR 은 쓰지 않음 (심화 미선택).

## 6. 화면 (`app.py`)

사이드바: 모드 선택(전체 포함), 항목·문서 색인 건수. 탭: 질의응답(모드별 대화 기록, 인용 근거, 문서 수집 기록) / 조건으로 모드 찾기(카드 → 모드 선택) / 모드 입문 가이드.
안내: 단계별 진행 표시와 수집 문서 제목, 키 누락·색인 0건 안내, 오류는 화면에 추적 정보 없이 `data/service/errors.log` 에만.

## 7. 비기능

| 번호 | 처리 |
|---|---|
| | 질문·검색어 단위 수집 캐시 |
| | 키는 `.env` (git 제외), `.env.example` 만 올림 |
| | 화면에 키·프롬프트 전문·오류 추적 없음 |
| | service/ 안에서 items(항목)·collect(수집·색인)·rag(검색·생성)·explore·app.py(UI) 분리. 팩마다 다른 값은 data/pack.yaml |
| | LLM 호출 timeout 120초·재시도 6회. 질문 중 외부 웹 호출 없음 |
| | README 5절 |
