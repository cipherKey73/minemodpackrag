"""6단계 1번. 질문 준비 (LLM 1회).

출력 (설계 그대로):
  question_en : 영어 질문
  names       : 질문이 가리키는 대상 이름. 공식 이름 추측이 아니라 사용자가 쓴 표현을 영어로 복원 (2026-10-22). 없으면 []
  mods        : 질문 속 모드 이름, 같은 방식으로 복원. 없으면 [] (설계 밖 추가 키, 2026-10-22 사용자 규칙)
  type        : "lookup"(조회형) / "list"(목록형)
  filter      : 목록형의 조건. 예: [{"field": "output count", "op": ">=", "value": 2}]. 없으면 []

실행 (시험): python -m pipeline.question_prep "크러셔 만드는 법"
"""
import json
import sys

SYSTEM = """You prepare questions about the Minecraft modpack FTB Skies 2 Aero for a retrieval system.
Return JSON with exactly these keys:
- "question_en": the question in English. Keep its meaning; translate if needed.
- "names": every specific game thing the question points to (items, blocks, machines, materials, mobs, places,
  effects, quests), not mods. Assume the user wrote or transliterated the name correctly. Restore the English
  expression the user meant from what they wrote (e.g. Korean "스틸 케이싱" -> "Steel Casing",
  "프리 러너" -> "Free Runner"). Do not replace it with an official name you guess, and do not add or drop words.
  Use [] if there are none.
- "mods": every mod name the question mentions, restored to English the same way (e.g. "메카니즘" -> "Mekanism").
  Use [] if there are none.
- "type": "list" if the question asks for all or several things that share a property
  (e.g. "what items ...", "all recipes for ...", "which machines ..."), otherwise "lookup".
- "filter": only for "list" questions with a condition, a list of {"field": short English description of the
  property, "op": one of "==", "!=", ">", ">=", "<", "<=", "contains", "value": number or string}.
  Use [] if there is no condition."""

TYPES = {"lookup", "list"}
OPS = {"==", "!=", ">", ">=", "<", "<=", "contains"}


def prepare(llm, model, question):
    resp = llm.chat.completions.create(
        model=model, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}])
    raw = json.loads(resp.choices[0].message.content)
    return validate(raw, question), raw


def validate(raw, question):
    """형식만 검사하고 고친다 (값을 지어내지 않음). 고친 내용은 problems 에 남긴다."""
    problems = []
    out = {"question_en": raw.get("question_en"), "names": raw.get("names"), "mods": raw.get("mods"),
           "type": raw.get("type"), "filter": raw.get("filter")}
    if not isinstance(out["question_en"], str) or not out["question_en"].strip():
        problems.append("question_en 없음: 원문 사용")
        out["question_en"] = question
    if not isinstance(out["names"], list) or not all(isinstance(n, str) for n in out["names"]):
        problems.append("names 형식 오류: []")
        out["names"] = []
    if not isinstance(out["mods"], list) or not all(isinstance(n, str) for n in out["mods"]):
        problems.append("mods 형식 오류: []")
        out["mods"] = []
    if out["type"] not in TYPES:
        problems.append(f"type 값 오류 ({out['type']}): lookup")
        out["type"] = "lookup"
    f = out["filter"]
    if not isinstance(f, list) or not all(
            isinstance(c, dict) and isinstance(c.get("field"), str) and c.get("op") in OPS and "value" in c
            for c in f):
        if f:
            problems.append(f"filter 형식 오류 ({f}): []")
        out["filter"] = []
    if out["type"] == "lookup" and out["filter"]:
        problems.append("조회형인데 filter 있음: 그대로 둠")
    out["problems"] = problems
    return out


if __name__ == "__main__":
    from pipeline.qa_min import MODEL, client
    sys.stdout.reconfigure(encoding="utf-8")
    llm = client()
    for q in sys.argv[1:]:
        prepared, _ = prepare(llm, MODEL, q)
        print(json.dumps({"question": q, **prepared}, ensure_ascii=False))
