"""파이프라인 공용 경로와 작은 도우미.

모든 단계는 파일 입력 -> 파일 출력이다. 경로는 여기 한 곳에서만 정한다.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"                       # rag_raw_20261021.zip 을 푼 곳
DUMP = RAW / "ragdump" / "20261021-221842"        # 게임에서 뽑은 덤프
KUBEJS = RAW / "kubejs"
INSTANCE_JSON = RAW / "minecraftinstance.json"
MOD_SOURCES_CSV = ROOT / "docs" / "mod_sources.csv"
SOURCES = ROOT / "sources"                        # 모드 소스 원문 (커밋 금지)
BUILD = ROOT / "data" / "build"                   # 단계별 출력

TARGETS_JSON = BUILD / "targets.json"
FETCH_REPORT_JSON = BUILD / "fetch_report.json"

# 코드를 써도 되는 판정 (mod_sources.csv 의 "판정" 열)
CODE_OK_VERDICTS = {"사용 가능", "사용 가능(조건)", "개인용만"}

# 첫 실행에서 코드를 받는 모드
FIRST_RUN_CODE_MODS = ["mekanism", "mekanismgenerators", "mekanismadditions", "mekanismtools"]

# 아이템 없이 플레이를 바꾸는 모드: 코드는 받지 않고 설정값만 쓴다
MANUAL_CONFIG_ONLY = ["ftbultimine", "carryon", "ftbchunks", "sereneseasons", "diet"]


def read_json(path):
    # 덤프 파일 일부는 BOM 이 붙어 있어 utf-8-sig 로 읽는다
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def read_mod_sources():
    """mod_sources.csv -> {modId: 행}"""
    with open(MOD_SOURCES_CSV, encoding="utf-8-sig", newline="") as f:
        return {row["modId"]: row for row in csv.DictReader(f)}


def dump_folders():
    """_index.json 의 폴더 목록 [{folder, kind}]"""
    return read_json(DUMP / "_index.json")["folders"]


def dump_file(folder, name):
    """덤프 폴더의 파일을 읽는다. 없으면 빈 리스트."""
    p = DUMP / folder / name
    return read_json(p) if p.exists() else []
