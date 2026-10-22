"""이름 인식 실험 (2026-10-22): 질문 준비 names 의 정확 일치 비율, 임베딩 임계값 정하기.

질문은 한국어 음차·번역 섞어서. expect 는 게임 표기 이름 (DB name_en 그대로), None 은 게임에 없는 이름.
결과: data/build/name_experiment.json

실행: python -m pipeline.name_experiment
"""
import json
import sys

from pipeline.common import BUILD
from pipeline.name_resolve import Names
from pipeline.qa_min import MODEL, client
from pipeline.question_prep import prepare

CASES = [
    ("크러셔 만드는 법 알려줘", ["Crusher"], []),
    ("철 광석 어디서 나와?", ["Iron Ore"], []),
    ("스틸 케이싱은 어디에 써?", ["Steel Casing"], []),
    ("오스뮴 광석으로 뭐 만들 수 있어?", ["Osmium Ore"], []),
    ("프리 러너 어떻게 만들어?", ["Free Runners"], []),
    ("메카수트 부츠 효과 뭐야", ["MekaSuit Boots"], []),
    ("인리치먼트 챔버 전력 얼마나 먹어?", ["Enrichment Chamber"], []),
    ("에너자이즈드 스멜터 레시피", ["Energized Smelter"], []),
    ("디지털 마이너 범위 얼마야", ["Digital Miner"], []),
    ("타임 크리스탈 어디 쓰여?", ["Time Crystal"], []),
    ("메카니즘 크러셔 전력 소모량", ["Crusher"], ["Mekanism"]),
    ("액추얼리 애디션 크러셔 만드는 법", ["Crusher"], ["Actually Additions"]),
    ("엘리트 크러싱 팩토리 만드는 법", ["Elite Crushing Factory"], []),
    ("스피드 업그레이드 4개 넣으면 얼마나 빨라져?", ["Speed Upgrade"], []),
    ("오스뮴 잉곳 만드는 법", ["Osmium Ingot"], []),
    ("베이직 컨트롤 서킷 레시피", ["Basic Control Circuit"], []),
    ("퓨얼우드 히터 연료 뭐 넣어?", ["Fuelwood Heater"], []),
    ("솔라 제너레이터 발전량", ["Solar Generator"], []),
    ("가스 버닝 제너레이터 만드는 법", ["Gas-Burning Generator"], []),
    ("레드스톤 가루 어디 써?", ["Redstone Dust"], []),
    ("다이아몬드 곡괭이 내구도", ["Diamond Pickaxe"], []),
    ("크리에이트 메카니컬 프레스 만드는 법", ["Mechanical Press"], ["Create"]),
    ("AE2 ME 컨트롤러 만드는 법", ["ME Controller"], ["AE2"]),
    ("블록 오브 오스뮴 레시피", ["Block of Osmium"], []),
    ("케미컬 인퓨저 쓰는 법", ["Chemical Infuser"], []),
    ("일렉트릭 펌프 만드는 법", ["Electric Pump"], []),
    ("블로프 기즈모 어디서 구해?", [None], []),
    ("슈퍼 크러셔 9000 레시피", [None], []),
]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    llm, N = client(), Names()
    rows = []
    for q, expect_names, expect_mods in CASES:
        prep, _ = prepare(llm, MODEL, q)
        row = {"q": q, "names": prep["names"], "mods": prep["mods"], "expect": expect_names,
               "expect_mods": expect_mods, "items": [], "mod_results": []}
        for m in prep["mods"]:
            k = m.strip().lower()
            exact = k in N.mods
            near = None if exact else N.nearest(m, "mod")
            row["mod_results"].append({"mod": m, "exact": exact, "near": near})
        for n in prep["names"]:
            k = n.strip().lower()
            exact = k in N.items
            near = N.nearest(n, "item")          # 정확 일치여도 점수 분포를 보려고 계산
            row["items"].append({"name": n, "exact": exact, "exact_display": N.display.get(k), "near": near})
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
    json.dump(rows, open(BUILD / "name_experiment.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
