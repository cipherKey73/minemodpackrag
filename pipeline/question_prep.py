"""6단계 1번. 질문 준비 (LLM 1회).

출력 (설계 그대로):
  question_en : 영어 질문
  names       : 질문 속 고유명사 (게임 안 영어 이름으로). 없으면 []
  type        : "lookup"(조회형) / "list"(목록형)
  filter      : 목록형의 조건. 예: [{"field": "output count", "op": ">=", "value": 2}]. 없으면 []

실행 (시험): python -m pipeline.question_prep "크러셔 만드는 법"
"""
import json
import sys

SYSTEM = """You prepare questions about the Minecraft modpack FTB Skies 2 Aero for a retrieval system.
Return JSON with exactly these keys:
- "question_en": the question in English. Keep its meaning; translate if needed.
- "names": every name of a game thing in the question (items, blocks, machines, materials, mods, mobs, places,
  effects, quests), even when written in lowercase, abbreviated, or in Korean (e.g. "crusher", "steel", "time crystal").
  Write each as the exact English in-game name the player most likely means, with the official spelling.
  For mod names, copy the spelling from the installed mod list below exactly.
  Do not add names that are not in the question. Use [] if there are none.
- "type": "list" if the question asks for all or several things that share a property
  (e.g. "what items ...", "all recipes for ...", "which machines ..."), otherwise "lookup".
- "filter": only for "list" questions with a condition, a list of {"field": short English description of the
  property, "op": one of "==", "!=", ">", ">=", "<", "<=", "contains", "value": number or string}.
  Use [] if there is no condition."""

TYPES = {"lookup", "list"}
OPS = {"==", "!=", ">", ">=", "<", "<=", "contains"}


def mod_names():
    """설치된 모드 이름 (덤프 mod.json 의 name 그대로). 모드 이름 철자를 맞추는 데 쓴다."""
    from pipeline.common import dump_file, dump_folders
    names = set()
    for f in dump_folders():
        m = dump_file(f["folder"], "mod.json")
        if isinstance(m, dict) and m.get("name"):
            names.add(m["name"])
    return sorted(names)


_SYSTEM_FULL = None


def system_prompt():
    global _SYSTEM_FULL
    if _SYSTEM_FULL is None:
        _SYSTEM_FULL = SYSTEM + "\n\nInstalled mods: " + "; ".join(mod_names())
    return _SYSTEM_FULL


def prepare(llm, model, question):
    resp = llm.chat.completions.create(
        model=model, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": system_prompt()}, {"role": "user", "content": question}])
    raw = json.loads(resp.choices[0].message.content)
    return validate(raw, question), raw


def validate(raw, question):
    """형식만 검사하고 고친다 (값을 지어내지 않음). 고친 내용은 problems 에 남긴다."""
    problems = []
    out = {"question_en": raw.get("question_en"), "names": raw.get("names"),
           "type": raw.get("type"), "filter": raw.get("filter")}
    if not isinstance(out["question_en"], str) or not out["question_en"].strip():
        problems.append("question_en 없음: 원문 사용")
        out["question_en"] = question
    if not isinstance(out["names"], list) or not all(isinstance(n, str) for n in out["names"]):
        problems.append("names 형식 오류: []")
        out["names"] = []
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
