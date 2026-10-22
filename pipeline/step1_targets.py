"""1단계. 대상 모드 선정 -> data/build/targets.json

- 데이터 대상: 덤프의 모든 네임스페이스 폴더
- 코드 대상: 아이템·블록·레시피를 등록 + 판정이 코드 사용 가능 + 소스 링크 있음
- 라이브러리: 코드 대상 클래스가 상속하는(조상) 클래스 중 다른 모드/외부 소유인 것
- 수동 추가: 아이템 없이 플레이를 바꾸는 모드는 설정값만
- KubeJS 스크립트 목록

실행: python -m pipeline.step1_targets
"""
from collections import defaultdict

from pipeline.common import (
    CODE_OK_VERDICTS, DUMP, FIRST_RUN_CODE_MODS, INSTANCE_JSON, KUBEJS,
    MANUAL_CONFIG_ONLY, TARGETS_JSON, dump_file, dump_folders, read_json,
    read_mod_sources, write_json,
)


def jar_dates():
    """minecraftinstance.json -> {jar 파일명: CurseForge 파일 날짜}"""
    inst = read_json(INSTANCE_JSON)
    out = {}
    for addon in inst.get("installedAddons", []):
        f = addon.get("installedFile") or {}
        name = f.get("fileNameOnDisk") or f.get("fileName") or addon.get("fileNameOnDisk")
        if name:
            out[name] = f.get("fileDate")
    return out


def load_all_classes():
    """덤프 전체 classes.json -> {클래스 이름: 정보}"""
    classes = {}
    for f in dump_folders():
        for c in dump_file(f["folder"], "classes.json"):
            classes[c["name"]] = c
    return classes


def ancestors(name, classes):
    """상위 클래스와 인터페이스를 끝까지 따라간다 (자기 자신 제외)."""
    seen, stack = set(), [name]
    while stack:
        c = classes.get(stack.pop())
        if not c:
            continue
        parents = ([c["superclass"]] if c.get("superclass") else []) + c.get("interfaces", [])
        for p in parents:
            if p not in seen:
                seen.add(p)
                stack.append(p)
    return seen


def main():
    sources = read_mod_sources()
    dates = jar_dates()
    classes = load_all_classes()

    data_targets, code_targets, code_excluded = [], [], []
    for f in dump_folders():
        folder, kind = f["folder"], f["kind"]
        if kind == "shared":
            continue
        counts = {
            "items": len(dump_file(folder, "items.json")),
            "blocks": len(dump_file(folder, "blocks.json")),
            "recipes": len(dump_file(folder, "recipes.json")),
            "config_files": len(dump_file(folder, "configs.json")),
        }
        data_targets.append({"namespace": folder, "kind": kind, "counts": counts})

        row = sources.get(folder)
        registers = counts["items"] + counts["blocks"] + counts["recipes"] > 0
        reason = None
        if kind != "mod":
            reason = "모드가 아닌 네임스페이스"
        elif row is None:
            reason = "mod_sources.csv 에 없음"
        elif row["판정"] not in CODE_OK_VERDICTS:
            reason = f"판정: {row['판정']}"
        elif not row["소스 링크"]:
            reason = "소스 링크 없음"
        elif not registers:
            reason = "아이템·블록·레시피 등록 없음"
        if reason:
            if kind == "mod":
                code_excluded.append({"modId": folder, "reason": reason})
            continue
        code_targets.append({
            "modId": folder,
            "name": row["모드"],
            "verdict": row["판정"],
            "jar": row["jar"],
            "jar_version": row["버전"],
            "jar_date": dates.get(row["jar"]),
            "version_basis": row["버전 기준"],
            "repo": row["소스 링크"],
            "license": row["저장소 라이선스"] or row["jar 라이선스"],
            "first_run": folder in FIRST_RUN_CODE_MODS,
            "counts": counts,
        })

    # 라이브러리: 코드 대상 모드가 소유한 클래스의 조상 중 코드 대상 밖의 것
    code_ids = {t["modId"] for t in code_targets}
    library = defaultdict(set)
    for c in classes.values():
        if c.get("owner") not in code_ids:
            continue
        for a in ancestors(c["name"], classes):
            owner = classes.get(a, {}).get("owner", "_unknown")
            if owner not in code_ids:
                library[owner].add(a)
    library_list = [
        {"owner": o, "class_count": len(v), "classes": sorted(v)}
        for o, v in sorted(library.items(), key=lambda kv: -len(kv[1]))
    ]

    present = {d["namespace"] for d in data_targets}
    manual = [{"modId": m, "present_in_dump": m in present, "use": "config_only"}
              for m in MANUAL_CONFIG_ONLY]

    scripts = sorted(str(p.relative_to(KUBEJS.parent)).replace("\\", "/")
                     for p in KUBEJS.rglob("*.js"))

    out = {
        "dump": DUMP.name,
        "summary": {
            "data_namespaces": len(data_targets),
            "code_targets": len(code_targets),
            "code_first_run": [t["modId"] for t in code_targets if t["first_run"]],
            "code_excluded": len(code_excluded),
            "library_owners": len(library_list),
            "kubejs_scripts": len(scripts),
        },
        "data_targets": data_targets,
        "code_targets": code_targets,
        "code_excluded": code_excluded,
        "library_classes": library_list,
        "manual_config_only": manual,
        "kubejs_scripts": scripts,
    }
    write_json(TARGETS_JSON, out)
    print(out["summary"])


if __name__ == "__main__":
    main()
