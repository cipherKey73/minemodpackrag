# MineModpackRAG — 마인크래프트 모드팩 그래프 RAG

모드팩의 **실제 게임 데이터, 인게임 가이드, 퀘스트, 모드 소스 코드**를 근거로 질문에 답하는 질의응답 서비스입니다. 모든 답변에 `[근거 n]` 출처를 붙입니다.

> 개인 프로젝트 · 2026.10 · Python, Streamlit, LangGraph, Neo4j, Chroma, Qwen3-Embedding(로컬), OpenAI 호환 LLM API

## 왜 만들었나

모드팩에서는 같은 모드라도 버전과 팩 설정에 따라 레시피와 수치가 달라집니다. 사용법은 모드마다 인게임 책이나 퀘스트에 흩어져 있고, 일부 값은 소스 코드에만 있습니다. 그래서 일반 검색이나 LLM의 사전 지식으로는 *지금 내가 하는 팩*에 맞는 답을 얻기 어렵습니다. 이 프로젝트는 팩에서 직접 뽑은 자료만 근거로 삼아 답하고, 근거가 없으면 "확인되지 않습니다"라고 답합니다.

대상 팩은 **FTB Skies 2: Aero 1.13.0**입니다. 팩 이름·버전·경로는 `data/pack.yaml` 한 곳에만 있어서, 이 파일만 바꾸면 다른 팩으로도 구축할 수 있습니다.

## 주요 기능

- **근거 기반 질의응답**: 질문에 맞는 근거를 찾아 답하고, 답변에서 인용한 근거만 원문 출처(JAR 경로, 퀘스트 ID)와 함께 보여 줍니다.
- **그래프 탐색 검색**: 아이템 → 레시피 → 재료처럼 관계를 따라가며 근거를 모읍니다. 처리 시간 같은 내부 수치는 모드 소스 코드에서 찾습니다.
- **이름 해석과 되묻기**: 질문 속 이름을 게임 안 실제 이름에 맞추고(약어 포함), 후보가 여럿이면 되묻습니다.
- **모드별 대화, 조건으로 모드 찾기, 모드 입문 가이드**
- **진행 상태 표시**: 처리 단계를 화면에 보여 줍니다. 오류 상세는 로그 파일에만 남깁니다.

## 구조

```mermaid
flowchart LR
    Q[질문] --> C[collect<br/>검색어 추출 → 문서 선별 → 분할·색인]
    C --> R[retrieve]
    R --> M[모드 메타데이터]
    R --> D[Chroma 문서 유사도 검색]
    R --> G[그래프 검색<br/>prepare → resolve → entry → walk → evidence → code]
    M & D & G --> A[generate<br/>근거만 사용, 근거 n 인용]
```

| 저장소 | 내용 |
|---|---|
| Neo4j | 게임 덤프의 아이템·블록·레시피·태그·설정 노드와 관계(노드 약 32.7만, 관계 약 168만), 모드 소스의 클래스·메서드 |
| Chroma | 모드 메타데이터 524건, 질문할 때 수집한 문서 조각, 그래프 검색 입구 청크 |
| 임베딩 캐시 | 청크 내용 해시별 Qwen3-Embedding-0.6B 벡터. 바뀐 청크만 다시 계산 |

### 구현하며 해결한 문제

- **GPU 메모리에 맞춘 임베딩**: 남은 GPU 메모리를 보고 배치 크기와 청크 길이를 정합니다. 메모리가 부족(OOM)하면 배치를 나눠 다시 시도하고, GPU가 없으면 CPU로 처리합니다.
- **청킹 전략**: 가이드와 퀘스트는 원래 구조와 상위 경로(breadcrumb)를 살려 나누고, Java 소스와 KubeJS 스크립트는 클래스·이벤트 단위로 나눕니다.
- **검색 품질 실험**: 49개 질문의 정답 근거 표를 기준으로 단계별 자동 채점기를 만들었습니다. 간선 종류 표, BM25 입구, 모드 범위 좁히기 같은 옵션을 하나씩 켜고 끄며 비교했습니다. 결과는 [docs/eval_changelog.md](docs/eval_changelog.md)에 있습니다.
- **설정 분리**: 검색 파라미터는 `pipeline/retrieval_config.yaml`, 서비스 설정은 `service/config.yaml`에 있어서 코드를 고치지 않고 조정할 수 있습니다.

자세한 설계는 [docs/RAG_파이프라인_설계.md](docs/RAG_파이프라인_설계.md)를 보세요.

## 실행

> 라이선스상 공개해도 되는 일부 모드로 만든 **시연용 데이터셋**이 있습니다. [demo/README.md](demo/README.md)를 따라 바로 실행할 수 있습니다.

전체 팩으로 구축하는 방법입니다(Windows PowerShell, Python 3.12 이상, Neo4j 5 이상).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env      # LLM API 키, NEO4J_DB_PASSWORD

.\.venv\Scripts\python.exe -m pipeline.load_v2 data/pack.yaml --load   # 그래프 적재
.\.venv\Scripts\python.exe -m pipeline.chunks_v2 data/pack.yaml        # 청크
.\.venv\Scripts\python.exe -m pipeline.embed_v2 data/pack.yaml         # 임베딩
.\.venv\Scripts\python.exe -m service.items                            # 모드 색인
.\.venv\Scripts\python.exe -m streamlit run app.py                     # http://localhost:8501
```

## 디렉터리

```text
app.py        Streamlit 화면
service/      RAG 서비스: 항목 색인, 문서 수집, LangGraph 파이프라인, 그래프 근거, 조건 탐색
pipeline/     그래프 구축·청킹·임베딩·질문 처리 그래프·평가
extract/      모드 소스 목록 생성, 버전에 맞춰 받기
guide_rag/    인게임 가이드 추출·색인 (초기 버전)
demo/         시연용 공개 데이터와 라이선스
docs/         설계 문서, 검색 개선 기록, 모드별 소스 라이선스 판정
```

## 데이터 출처와 이용 조건

정식으로 설치한 모드팩에서 개인적·비상업적 용도로 자료를 추출해 분석합니다. 원본 덤프, DB, 팩 퀘스트는 저장소에 올리지 않습니다.

| 출처 | 이용 조건 |
|---|---|
| 게임 런타임 덤프 (직접 만든 덤프 모드로 추출) | 개인용 추출. 원본은 공개하지 않음 |
| 모드 JAR 안 인게임 가이드 | 각 모드 원저작자의 조건을 따름 |
| 팩 퀘스트, 팩 overrides | 팩 제작자(FTB)의 저작물. 공개하지 않음 |
| 모드 소스 코드 (공개 GitHub) | `docs/mod_sources.csv`의 라이선스 판정을 따름. 디컴파일하지 않음 |
| `demo/` 시연 데이터 | MIT·CC0 모드만 포함 (`demo/LICENSES/`) |
| Qwen3-Embedding-0.6B | Apache-2.0 |

## 한계

- 목록형 질문의 답이나 되묻는 답에는 `[근거 n]`이 붙지 않습니다.
- 소스를 받을 수 없는 모드(라이선스나 버전 문제)의 내부 수치는 "확인할 수 없음"으로 답합니다.
- 영어 팩 기준입니다. 한국어로 질문하면 영어로 번역해 검색하고, 질문한 언어로 답합니다.
