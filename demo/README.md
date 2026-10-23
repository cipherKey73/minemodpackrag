# 시연용 데이터셋 (재배포 가능한 모드 3개)

FTB Skies 2: Aero 모드팩 그래프 RAG 를 **git clone 직후 바로 돌려 볼 수 있게** 만든 작은 데이터셋입니다.
전체 팩(모드 480여 개) 데이터는 라이선스 때문에 올리지 않고, 재배포가 허용된 모드만 담았습니다.
그래서 **아래 모드에 대한 질문에만** 답합니다. 다른 모드를 물으면 데이터가 없다고 답하거나 찾지 못합니다.

## 담긴 모드와 라이선스

| 모드 | 버전 | 라이선스 | 원문 |
|---|---|---|---|
| Mystical Agriculture | 8.0.28 | MIT | [LICENSES/mysticalagriculture-MIT.txt](LICENSES/mysticalagriculture-MIT.txt) |
| Mystical Agradditions | 8.0.14 | MIT | [LICENSES/mysticalagradditions-MIT.txt](LICENSES/mysticalagradditions-MIT.txt) |
| Hostile Neural Networks | 6.5.1 | MIT | [LICENSES/hostilenetworks-MIT.txt](LICENSES/hostilenetworks-MIT.txt) |
| Oritech | 1.2.12 | CC0-1.0 | [LICENSES/oritech-CC0.txt](LICENSES/oritech-CC0.txt) |

라이선스는 jar 안의 표기와 소스 저장소의 LICENSE 파일이 둘 다 MIT 또는 CC0 인 것만 골랐습니다 (전체 대조표: `docs/mod_sources.csv`).
텍스처·모델 같은 그림 자산은 넣지 않았습니다 (Oritech 의 일부 텍스처는 CC BY-NC 라서 특히 제외).

## 일부러 뺀 것 (모드팩 전용)

모드팩(FTB) 자체가 만든 내용은 라이선스가 확인되지 않아 넣지 않았습니다.

- 팩 퀘스트, 팩 가이드(kubejs/assets), 팩 동반 모드 설정
- 팩이 덮어쓴 레시피·태그·루트테이블 (팩 datapacks, kubejs/data 에 같은 경로가 있는 것) 61건
- KubeJS 스크립트가 바꾸거나 지운 레시피 34건, 팩 데이터 파일 134건
- 팩이 기본값에서 바꾼 설정값 (기본값과 같은 설정만 넣음)

그래서 레시피는 팩에서 바뀐 것이 빠진 **모드 원래 레시피**입니다. 실제 팩에서 하는 답과 다를 수 있습니다.
레시피 재료로 나오는 바닐라·다른 모드 아이템은 ID 와 영어 이름만 있는 "이름표" 노드(`demo_stub: true`)로만 들어 있습니다.

## 들어 있는 것 (`demo/data`, 약 32MB)

| 파일 | 내용 |
|---|---|
| `graph_nodes.jsonl`, `graph_rels.jsonl` | Neo4j 그래프 일부 (노드 9,717, 관계 26,262) |
| `build_v2/chunks.jsonl` | 청크 2,982개 (아이템·블록·레시피·가이드 원문) |
| `build_v2/emb_cache/` | 위 청크의 Qwen3-Embedding-0.6B 벡터 2,935개 (다시 임베딩 안 함) |
| `dump/` | 이름 사전용 게임 덤프 일부 (lang_en_us, jei_ingredients, mod.json) |
| `sources/` | 코드 근거로 쓰는 모드 자바 소스 235개 파일 (MIT/CC0) |

모두 게임·모드에서 뽑은 원본 그대로입니다. LLM 이 만든 내용은 없습니다.

## 실행 방법

준비물: Python 3.12 이상 (만든 PC 는 3.14), [Neo4j](https://neo4j.com/download/) 5 이상(Desktop 또는 서버), GMS(OpenAI 호환) API 키(답변 생성용, 각자 본인 키).

```powershell
# 1. 패키지 (torch 가 커서 몇 분 걸림)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r demo\requirements-demo.txt

# 2. .env 만들기: .env.example 을 복사하고 아래 값을 채움
copy .env.example .env
#   GMS_KEY=<본인 GMS 키>
#   NEO4J_DB_PASSWORD=<Neo4j 비밀번호>
#   (Neo4j 주소·DB 가 기본값이 아니면 NEO4J_HTTP_URL=http://127.0.0.1:7474, NEO4J_DATABASE=neo4j)

# 3. Neo4j 를 켠 상태에서 시연 데이터 넣기 (약 15초)
.\.venv\Scripts\python.exe demo\setup_demo.py
#   Neo4j 데이터베이스가 비어 있지 않으면 멈춥니다. 비우고 넣으려면 --wipe

# 4. 화면 실행
.\.venv\Scripts\python.exe -m streamlit run app.py
```

처음 질문할 때 질문 임베딩 모델(Qwen/Qwen3-Embedding-0.6B, 약 1.2GB)을 Hugging Face 에서 내려받습니다. CPU 로 돌아가므로 GPU 는 필요 없습니다.

명령줄에서 바로 물어볼 수도 있습니다.

```powershell
.\.venv\Scripts\python.exe -m pipeline.qa_v2 data/pack.yaml "How do I get Inferium Essence?"
```

## 시험해 본 질문 (2026-10-23, 깨끗한 폴더 + 빈 Neo4j DB 에서)

| 질문 | 결과 |
|---|---|
| How do I get Inferium Essence? | 몹 처치, Inferium Ore 채굴·제련, Inferium Seeds 재배 (가이드·레시피 근거) |
| Hostile Neural Networks Simulation Chamber는 무엇을 하고 어떻게 만들어? | 역할(Inference/Training)과 조합법 (아이템·레시피·코드 근거) |
| Oritech Pulverizer 만드는 법 알려줘 | 조합법 |
| Prudentium Essence로 만들 수 있는 아이템은? | 결과물 목록 |

설치(3단계)는 14.6초, 질문은 하나에 약 10~25초 걸렸습니다.

## 다시 만들기 (원본 데이터가 있는 PC 에서만)

`demo/modset.yaml` 의 모드 목록을 바꾸고 `python demo/export_demo.py` 를 실행하면 Neo4j 와 `data/` 에서 다시 뽑습니다.
