# MineModpackRAG — 마인크래프트 모드팩 그래프 RAG

**모드팩의 버전과 설정에 맞춰, 근거를 붙여 답하는 질의응답 서비스입니다.**

> 개인 프로젝트 · 2026.10 · Python, Streamlit, LangGraph, Neo4j, Chroma, Qwen3-Embedding-0.6B(로컬), OpenAI 호환 LLM API

대상은 **FTB Skies 2: Aero 1.13.0**입니다. 게임에서 직접 뽑은 데이터(아이템·레시피·설정), 모드 안의 인게임 가이드, 팩 퀘스트, 모드 소스 코드를 그래프(Neo4j)와 벡터 DB(Chroma)에 저장합니다. 질문이 들어오면 맞는 근거를 찾아 `[근거 n]` 번호를 붙여 답합니다. 팩 이름·버전·경로는 `data/pack.yaml`에만 있고 코드에는 없어서, 다른 모드팩도 이 파일만 바꿔 구축할 수 있습니다.

> 라이선스상 공개해도 되는 모드만 담은 **시연용 데이터셋**이 있습니다. 바로 실행해 보려면 [demo/README.md](demo/README.md)를 보세요.

## 1. 왜 만들었나

마인크래프트 모드팩은 수백 개의 모드를 묶은 것입니다. 같은 모드라도 버전과 팩 설정에 따라 정답이 달라집니다. 일반 검색이나 LLM의 사전 지식으로는 사용자가 실제로 플레이하는 환경을 반영하기 어렵습니다.

사용법도 모드마다 인게임 책이나 팩 전용 퀘스트 북에 흩어져 있어서, 기능 하나를 이해하려면 여러 가이드를 찾아 읽어야 합니다. 게임 안에서만 볼 수 있는 정보는 게임을 켜지 않으면 찾기 어렵고, 처리 시간 같은 일부 수치는 소스 코드에만 있습니다.

그래서 팩에서 뽑은 자료만 근거로 쓰고, 출처와 버전을 함께 보여 주는 RAG가 필요하다고 봤습니다. 이 서비스가 특히 신경 쓴 질문은 다음과 같습니다.

| 질문 예시 | 근거 없이 답하면 생기는 문제 |
|---|---|
| "이 모드팩에서 엔더펄을 빨리 얻는 방법은?" | 여러 모드에 획득 경로가 있고 팩이 레시피를 바꿨을 수 있는데, 한 가지 방법을 최선이라고 단정함 |
| "이 기계는 전력을 얼마나 쓰고, 계산식은?" | 모드 버전과 팩 설정에 따라 값이 다른데, 문서에 없는 공식을 지어냄 |
| "블러드 매직은 어떻게 시작해?" | 팩 제작자가 진행 방식을 바꿨을 수 있는데, 오래된 위키의 일반적인 방법을 그대로 안내함 |

영어 팩 사용자가 기본 대상입니다. 많은 모드가 한국어를 지원하지 않거나 번역 품질이 낮아서 영어 원문이 가장 정확하기 때문입니다. 저장 자료는 영어 원문이고, 한국어로 질문하면 LLM이 영어로 옮겨 검색한 뒤 질문한 언어로 답합니다. 고유한 아이템 이름은 영어 그대로 쓰거나 소리 나는 대로 적는 것을 권합니다.

## 2. 화면과 기능

| 기능 | 동작 |
|---|---|
| 모드 선택 | 왼쪽에서 모드를 고름("전체"도 가능). 항목·문서 색인 건수를 항상 표시 |
| 모드별 대화 | 모드마다 대화 기록을 따로 유지 |
| 질의응답 | 문서 수집 → 근거 검색 → 답변. 답변 본문에 `[근거 n]` 표시 |
| 근거 표시 | 답변에서 인용한 근거만 제목·출처 유형·원문 출처와 함께 표시. 인용이 없으면 안내 |
| 문서 수집 기록 | 뽑은 검색어, 이미 수집한 검색어, 항상 넣은 모드 자체 문서, 선별하거나 버린 문서, 새로 만든 조각 수 |
| 조건으로 모드 찾기 | 자연어 조건 → 모드 색인에서 후보 검색 → 조건에 맞는 모드만 카드로 표시. 카드를 누르면 그 모드 대화로 이동 |
| 모드 입문 가이드 | 선택한 모드의 퀘스트·가이드만 근거로 시작 순서를 정리 |
| 그래프 검색 | 레시피·설정을 그래프로 따라가고, 소스에만 있는 값(처리 시간 등)은 소스 코드에서 찾음 |
| 이름 해석과 되묻기 | 질문 속 이름을 게임 안 실제 이름에 맞춤(약어 포함). 여러 모드에 같은 이름이 있으면 되물음 |
| 진행·오류 안내 | 단계별 진행 표시, 키 누락·색인 0건 안내. 오류 추적 정보는 `data/service/errors.log`에만 남김 |

## 3. 구조와 처리 과정

### 질문 처리 (LangGraph)

```text
service/rag.py      collect ──▶ retrieve ──▶ generate
                     │            │             └ 프롬프트 3: 근거만 사용, [근거 n], 근거 없으면 "확인되지 않습니다"
                     │            ├ 선택한 모드의 메타데이터 청크 (항상)
                     │            ├ Chroma documents: 그 모드로 좁혀 유사도 검색 (Top-k = retrieve.top_k_docs)
                     │            └ 그래프 검색 pipeline/qa_graph.py:
                     │                prepare → resolve → (ask_back | entry) → (list_tools | walk) → evidence → code
                     └ 프롬프트 1(검색어 추출, 모드팩 전문가 역할) → 문서 묶음 검색 → 프롬프트 2(후보 선별) → 분할·색인
```

- 문서 컬렉션 근거와 그래프 근거를 합치고, 같은 원본은 한 번만 넣습니다.
- 이미 수집한 질문·검색어는 다시 수집하지 않습니다(`data/service/collect_cache.json`).
- 청크 크기·겹침(1000/200), Top-k, 후보 수는 `service/config.yaml`에, 그래프 검색 값은 `pipeline/retrieval_config.yaml`에 있어서 코드를 고치지 않고 바꿀 수 있습니다.

### 저장소

| 저장소 | 내용 |
|---|---|
| Neo4j | 덤프 레코드 노드·관계(노드 약 32.7만, 관계 약 168만), 모드 소스의 클래스·메서드 |
| Chroma `data/chroma` | `item_meta`(모드 524개), `documents`(질문할 때 수집한 문서 조각, ID `항목ID:문서ID:순번`), `graph_entry`(그래프 검색 입구 청크) |
| `data/build_v2/emb_cache` | 청크 내용 해시별 임베딩 캐시(Qwen3-Embedding-0.6B, 로컬). 같은 내용은 다시 계산하지 않음 |

### 구현하며 해결한 문제

- **GPU 메모리에 맞춘 임베딩**: 남은 GPU 메모리를 보고 배치 크기와 청크 길이를 정합니다. 메모리가 부족(OOM)하면 배치를 나눠 다시 시도하고, GPU가 없으면 CPU로 처리합니다.
- **구조를 살린 청킹**: 가이드·퀘스트는 문서 구조와 상위 경로를 살려 나누고, Java 소스는 외부 파서 없이 중괄호 짝을 맞춰 클래스·메서드 단위로, KubeJS는 이벤트 블록 단위로 나눕니다.
- **허브 노드 제어**: 레시피 수천 개가 함께 쓰는 노드를 그대로 펼치면 질문 하나에 74초가 걸렸습니다. 이웃이 많은 관계는 질문과 가까운 노드만 따라가도록 바꿨습니다.
- **검색 품질 실험**: 질문 19개의 정답 근거표를 만들고, 입구·도착·근거 단계별로 자동 채점하는 도구를 만들었습니다. 숨긴 문항으로 과적합 여부도 확인했습니다. 최종 그래프 검색은 정답 노드 49개 중 42개를 근거로 찾았습니다. 비슷한 토큰을 쓰는 벡터 검색만으로는 26개였습니다. 과정은 [검색 개선 실험](docs/retrieval_experiments.md)에 정리했습니다.

설계 전체는 [RAG 파이프라인 설계](docs/RAG_파이프라인_설계.md)를 보세요.

## 4. 실행 방법

명령은 Windows PowerShell 기준이며 프로젝트 루트에서 실행합니다. 개발 환경은 Python 3.14입니다(3.12 이상 필요).

### 준비

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env      # LLM API 키(GMS_KEY), NEO4J_DB_PASSWORD 입력
```

- Neo4j 5 이상(Desktop 또는 서버)을 켜 둡니다.
- `.env`는 git에 올리지 않고, 키는 코드에 넣지 않습니다.
- LLM은 OpenAI 호환 API를 씁니다.

### 데이터 구축

```powershell
.\.venv\Scripts\python.exe -m pipeline.load_v2 data/pack.yaml --load    # 그래프 적재 (덤프·퀘스트·가이드·jar JSON·소스)
.\.venv\Scripts\python.exe -m pipeline.chunks_v2 data/pack.yaml         # 청크
.\.venv\Scripts\python.exe -m pipeline.embed_v2 data/pack.yaml          # 임베딩 (바뀐 청크만, GPU 빈 메모리에 맞춤)
.\.venv\Scripts\python.exe -m pipeline.chroma_load data/pack.yaml       # 그래프 검색 입구 벡터를 Chroma에 적재
.\.venv\Scripts\python.exe -m service.items                             # 모드 색인 (다시 실행해도 건수가 늘지 않음)
```

적재·청크·임베딩처럼 큰 작업은 한 번에 하나씩 실행합니다.

### 화면 실행

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py           # http://localhost:8501
```

### 확인용 명령

| 명령 | 하는 일 |
|---|---|
| `python -m service.items --show mekanism` | 모드 1건의 색인 텍스트 출력 |
| `python -m service.collect --stats` | 수집 문서 수, 조각 수, 청크 설정별 조각 수 |
| `python -m service.collect --reindex` | 수집한 문서를 현재 `service/config.yaml`의 청크 크기·겹침으로 다시 색인(LLM 호출 없음) |
| `python -m service.collect --reset` | 문서 컬렉션과 수집 캐시를 비움 |
| `python -m service.rag --draw` | LangGraph 구조(mermaid) 출력 |
| `python -m pipeline.qa_v2 data/pack.yaml "질문"` | 명령줄에서 그래프 검색으로 바로 질문 |
| `python -m pipeline.eval_v2 data/pack.yaml --modes off` | 정답표 기준 단계별 검색 채점 |

## 5. 디렉터리

```text
├─ app.py                  # Streamlit 화면
├─ service/                # RAG 서비스: config.yaml, items(모드 색인), collect(프롬프트 1·2, 문서 색인),
│                          #   rag(LangGraph collect→retrieve→generate), graph_search(그래프 근거), explore(조건 탐색)
├─ pipeline/               # 그래프 구축·검색: load_v2, chunks_v2, embed_v2, chroma_load, qa_v2(질문 처리 그래프), eval_v2(채점),
│                          #   retrieval_config.yaml, graph_schema_v2.yaml, edge_kinds.yaml
├─ extract/                # 모드 소스 목록 만들기, 버전에 맞춰 받기
├─ guide_rag/              # 초기 버전: 인게임 가이드만 검색하는 RAG
├─ docs/                   # 설계 문서, 검색 개선 실험, 모드별 소스 라이선스 판정(mod_sources.csv)
├─ demo/                   # 시연용 공개 데이터 (demo/README.md)
└─ data/                   # (git 제외) pack.yaml, 덤프, 추출 자료, build_v2, chroma, models
```

## 6. 데이터 출처와 이용 조건

전제: 정식으로 설치한 모드팩에서 개인이 비상업적 목적으로 자료를 추출·저장·분석합니다(저작권법 제30조 사적 복제). 원문·DB·덤프는 저장소에 올리지 않습니다(`.gitignore`의 `/data/`).

| 출처 | 사용 내용 | 이용 조건 |
|---|---|---|
| 게임 런타임 덤프 (직접 만든 덤프 모드로 팩을 실행해 추출) | 아이템·블록·레시피·태그·JEI·설정·`mod.json` | 설치한 팩에서 개인용으로 추출. 원본은 공개하지 않음 |
| 모드 JAR 안 인게임 가이드 (Patchouli, GuideME 등) | 모드 사용법 문서 | 각 모드 원저작자의 조건을 따름. 코드 라이선스(MIT 등)를 가이드 자산에 그대로 적용하지 않음 |
| 팩 퀘스트 (FTB Quests 파일), 팩 `overrides` (데이터팩·KubeJS) | 진행 순서·퀘스트 설명, 팩이 바꾼 레시피·설정 | 팩 제작자(FTB)의 저작물. 이용 조건이 확인되지 않아 공개·재배포하지 않음 |
| 모드 소스 코드 (공개 GitHub 저장소, JAR 버전에 맞춘 태그·커밋) | 소스에만 있는 값과 동작 | `docs/mod_sources.csv`의 라이선스 판정을 따름. "개인용만"으로 판정한 소스는 공개 저장소에 올리지 않음. **디컴파일하지 않음** |
| [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | 로컬 임베딩 | Apache-2.0 |
| OpenAI 호환 LLM API | 질문 준비, 검색어 추출, 후보 선별, 답변 생성 | 질문과 근거 발췌문이 API로 전달됨. 서비스 약관을 따름 |

- 문서 조각마다 원문 출처(JAR 이름과 파일 경로, 퀘스트 ID)를 함께 저장하고 화면에 표시합니다.
- 모드별 판정 근거와 조사 내용은 `docs/mod_sources.csv`에 있습니다. 이 README가 자료에 새로운 이용 허락을 주지는 않습니다.
- 온라인 위키나 CurseForge API 같은 외부 사이트에서 자동으로 수집한 자료는 쓰지 않습니다.

## 7. 현재 한계

- 목록형 질문의 답과 되묻는 답에는 `[근거 n]`이 붙지 않습니다.
- 조건으로 모드 찾기는 모드 메타데이터만 봅니다. 설명이 짧은 모드가 많아 결과가 적게 나올 수 있습니다.
- 소스 코드가 없는 모드(라이선스에서 제외했거나 버전이 맞지 않는 경우)의 내부 수치는 "확인할 수 없음"으로 답합니다.
- 질문과 원문의 표현이 크게 다르면(예: "Airship Station"을 "ship"이라고만 부르는 퀘스트) 입구에서 찾지 못할 수 있습니다.
