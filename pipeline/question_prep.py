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
  When a mod name is attached in front of a thing ("X의 Y", "Y of X", "X's Y") and X is a mod, put X in "mods"
  and only Y in "names" (e.g. "아이언퍼네스의 화로" -> mods ["Iron Furnaces"], names ["Furnace"]).
  If you are not sure whether a name is a mod or a thing, put it in both "mods" and "names".
  Use [] if there are none.
- Spelling: if the user wrote a name in English (Latin letters), copy it exactly as written, typos included.
  Do not correct it and do not replace it with a similar-looking official name. This applies to "names" and "mods".
- "type": "list" only if the answer is a set of different things that share a property
  (e.g. "what items ...", "all recipes for ...", "which machines ..."). Questions that ask for a number, amount,
  method, reason, or condition (how many, how much, how to, why, when) are "lookup", even if the number is large.
- "filter": only for "list" questions with a condition, a list of {"field": short English description of the
  property, "op": one of "==", "!=", ">", ">=", "<", "<=", "contains", "value": number or string}.
  Use [] if there is no condition.
- "scope": "single_mod" if everything the question asks about belongs to one mod (and its add-ons) that the question
  names, otherwise "cross_mod" (things from several mods, comparisons across mods, vanilla mechanics, or no mod named).

Examples (not from any test set):
Q: 써멀의 펄버라이저 하나로 1분에 광석 몇 개 갈 수 있어요?
A: {"question_en": "How many ores can one Thermal Pulverizer grind per minute?", "names": ["Pulverizer"],
    "mods": ["Thermal"], "type": "lookup", "filter": [], "scope": "single_mod"}
Q: 화염 저항 주는 장비는 뭐가 있나요?
A: {"question_en": "What equipment gives fire resistance?", "names": [], "mods": [], "type": "list",
    "filter": [{"field": "effect", "op": "contains", "value": "fire resistance"}], "scope": "cross_mod"}
Q: Botnaia mana spreder는 어떻게 만들어요?
A: {"question_en": "How do I make the Botnaia mana spreder?", "names": ["mana spreder"], "mods": ["Botnaia"],
    "type": "lookup", "filter": [], "scope": "single_mod"}
Q: 소피스티케이티드 백팩 용량 늘리는 법
A: {"question_en": "How do I increase the capacity of a Sophisticated Backpack?",
    "names": ["Sophisticated Backpack"], "mods": ["Sophisticated Backpacks"], "type": "lookup", "filter": [],
    "scope": "single_mod"}"""

TYPES = {"lookup", "list"}
SCOPES = {"single_mod", "cross_mod"}
PROMPT_VERSION = "3"   # 프롬프트가 바뀌면 올린다 (질문 준비 캐시 키). 2: scope 추가, 3: 2026-10-23 사용자 검토 6가지 (type 숫자 질문, X의 Y, 철자 그대로, 모드/이름 둘 다, temperature 0, 예시)
OPS = {"==", "!=", ">", ">=", "<", "<=", "contains"}


NO_TEMP = False


def prepare(llm, model, question):
    kw = dict(model=model, response_format={"type": "json_object"},
              messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}])
    global NO_TEMP
    if not NO_TEMP:
        try:   # 같은 질문이면 같은 결과가 나오게 temperature 0 (gpt-6-luna 는 안 받음 -> 기본값, 한 번 실패하면 다시 시도 안 함)
            resp = llm.chat.completions.create(temperature=0, **kw)
            return validate(json.loads(resp.choices[0].message.content), question), None
        except Exception as e:
            if "temperature" not in str(e):
                raise
            NO_TEMP = True
    resp = llm.chat.completions.create(**kw)
    raw = json.loads(resp.choices[0].message.content)
    return validate(raw, question), raw


def validate(raw, question):
    """형식만 검사하고 고친다 (값을 지어내지 않음). 고친 내용은 problems 에 남긴다."""
    problems = []
    out = {"question_en": raw.get("question_en"), "names": raw.get("names"), "mods": raw.get("mods"),
           "type": raw.get("type"), "filter": raw.get("filter"), "scope": raw.get("scope")}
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
    if out["scope"] not in SCOPES:   # 모르면 넓게 (좁히기는 틀리면 정답이 통째로 빠지므로)
        problems.append(f"scope 값 오류 ({out['scope']}): cross_mod")
        out["scope"] = "cross_mod"
    out["problems"] = problems
    return out


if __name__ == "__main__":
    from pipeline.qa_min import MODEL, client
    sys.stdout.reconfigure(encoding="utf-8")
    llm = client()
    for q in sys.argv[1:]:
        prepared, _ = prepare(llm, MODEL, q)
        print(json.dumps({"question": q, **prepared}, ensure_ascii=False))
