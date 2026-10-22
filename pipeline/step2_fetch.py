"""2단계. 소스 수집 -> sources/<modId>/, data/build/fetch_report.json

받는 버전 우선순위: 태그 > 1.21.1 브랜치에서 jar 날짜 이전 마지막 커밋 > 기본 브랜치.
받은 태그·브랜치·커밋 SHA 를 반드시 기록한다 (브랜치는 움직이므로).
.java 파일과 LICENSE 만 받는다 (sparse checkout).

실행: python -m pipeline.step2_fetch            (첫 실행: Mekanism 4종)
      python -m pipeline.step2_fetch --all      (targets.json 의 코드 대상 전체)
"""
import argparse
import re
import shutil
import subprocess
from datetime import datetime, timezone

from pipeline.common import (
    FETCH_REPORT_JSON, SOURCES, TARGETS_JSON, read_json, write_json,
)

REPOS = SOURCES / "_repos"

# 한 저장소에 여러 모드가 들어 있는 경우: modId -> 저장소 안의 소스 폴더들
MONOREPO_MODULES = {
    "mekanism": ["src/main/java", "src/api/java"],
    "mekanismgenerators": ["src/generators/java"],
    "mekanismadditions": ["src/additions/java"],
    "mekanismtools": ["src/tools/java"],
}


def git(*args, cwd=None):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout.strip()


def parse_basis(basis):
    """'태그 v1.2.3' / '브랜치 1.21.1' / 그 밖 -> (종류, 이름)"""
    m = re.match(r"태그\s+(\S+)", basis)
    if m:
        return "tag", m.group(1)
    m = re.match(r"브랜치\s+(\S+)", basis)
    if m:
        return "branch", m.group(1)
    return "default", None


def repo_url(link):
    return link.rstrip("/") + ("" if link.endswith(".git") else ".git")


def checkout(target):
    """저장소를 받아 정해진 커밋으로 맞춘다. 같은 저장소·같은 ref 는 한 번만 받는다."""
    kind, ref = parse_basis(target["version_basis"])
    url = repo_url(target["repo"])
    name = url.rstrip("/").split("/")[-1].removesuffix(".git").lower()
    dest = REPOS / f"{name}__{ref or 'default'}".replace("/", "_")
    sparse = ["/**/*.java", "/LICENSE*", "/COPYING*"]

    if not (dest / ".git").exists():
        REPOS.mkdir(parents=True, exist_ok=True)
        if kind == "tag":
            # 태그는 고정이므로 얕게 받는다
            git("clone", "--filter=blob:none", "--sparse", "--depth", "1",
                "--branch", ref, url, str(dest))
        else:
            # 브랜치/기본 브랜치: 날짜로 커밋을 고르려면 이력이 필요하다 (blob 은 생략)
            args = ["clone", "--filter=blob:none", "--sparse", "--no-checkout"]
            if kind == "branch":
                args += ["--branch", ref]
            git(*args, url, str(dest))
        git("sparse-checkout", "set", "--no-cone", *sparse, cwd=dest)

    resolved = {"kind": kind, "ref": ref}
    if kind == "tag":
        resolved["commit"] = git("rev-parse", "HEAD", cwd=dest)
    else:
        branch = ref or git("rev-parse", "--abbrev-ref", "origin/HEAD", cwd=dest).split("/", 1)[-1]
        resolved["ref"] = branch
        before = target.get("jar_date")
        if before:
            sha = git("rev-list", "-1", f"--before={before}", f"origin/{branch}", cwd=dest)
            resolved["selected_by"] = f"jar 날짜 {before} 이전 마지막 커밋"
        else:
            sha = git("rev-parse", f"origin/{branch}", cwd=dest)
            resolved["selected_by"] = "jar 날짜 없음: 브랜치 끝"
        git("checkout", "--quiet", sha, cwd=dest)
        resolved["commit"] = sha
    resolved["commit_date"] = git("log", "-1", "--format=%cI", cwd=dest)
    resolved["commit_subject"] = git("log", "-1", "--format=%s", cwd=dest)
    return dest, resolved


def copy_sources(mod_id, repo_dir):
    """sources/<modId>/ 에 이 모드의 .java 만 복사한다."""
    out = SOURCES / mod_id
    if out.exists():
        shutil.rmtree(out)
    roots = MONOREPO_MODULES.get(mod_id, ["."])
    count = 0
    for r in roots:
        src = repo_dir / r
        for p in src.rglob("*.java"):
            rel = p.relative_to(repo_dir)
            # 테스트·게임테스트·데이터 생성 코드는 제외
            if any(part in ("test", "gameTest", "datagen") for part in rel.parts):
                continue
            dst = out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            count += 1
    for lic in list(repo_dir.glob("LICENSE*")) + list(repo_dir.glob("COPYING*")):
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(lic, out / lic.name)
    return roots, count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    targets = read_json(TARGETS_JSON)["code_targets"]
    if not args.all:
        targets = [t for t in targets if t["first_run"]]

    report = []
    for t in targets:
        entry = {
            "modId": t["modId"], "jar": t["jar"], "jar_version": t["jar_version"],
            "jar_date": t["jar_date"], "verdict": t["verdict"], "license": t["license"],
            "repo": t["repo"], "version_basis": t["version_basis"],
        }
        try:
            repo_dir, resolved = checkout(t)
            roots, n = copy_sources(t["modId"], repo_dir)
            entry.update(status="ok", resolved=resolved,
                         repo_dir=str(repo_dir.relative_to(SOURCES.parent)).replace("\\", "/"),
                         source_roots=roots,
                         source_dir=f"sources/{t['modId']}", java_files=n)
        except Exception as e:  # 실패도 기록으로 남긴다
            entry.update(status="error", error=str(e))
        print(entry["modId"], entry["status"], entry.get("resolved", {}).get("commit"), entry.get("java_files"))
        report.append(entry)

    write_json(FETCH_REPORT_JSON, {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mods": report,
    })


if __name__ == "__main__":
    main()
