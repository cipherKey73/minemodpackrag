"""Clone mod sources at the commit that matches the jar version (public repos only, no decompiling).

Usage: python fetch_by_version.py <fetch_list.csv> <sources dir> [--priority 1]

Rows need a repo (from build_fetch_list.py).
- tag filled          : shallow clone of that tag.
- tag empty           : blobless clone of the branch named in version_basis ("브랜치 X"; "기본 브랜치" = default),
                        then the version file gradle.properties is read along first-parent history. The picked commit is
                        the last one whose gradle.properties still contains the jar version (end of that version's range);
                        the first one is kept as range_start. No match -> nothing checked out, reported as "no version match".
Rows that share repo + ref are cloned once; the others get .fetched.json pointing at the shared folder.
Output: <sources dir>/<mod_id>/<version>/ and .fetched.json {repo, ref, commit, method, range_start, shared_with}
"""
import csv
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ENV = dict(os.environ, GIT_TERMINAL_PROMPT="0")
MC_PREFIX = re.compile(r"^1\.\d+(?:\.\d+)?-")


def git(*args, cwd=None, timeout=1800):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=timeout, env=ENV,
                          encoding="utf-8", errors="replace")


def branch_of(basis):
    m = re.match(r"브랜치 (\S+)", basis or "")
    return m.group(1) if m else ""


def version_needles(version):
    out = [version]
    short = MC_PREFIX.sub("", version)
    if short != version:
        out.append(short)
    return out


def find_version_commit(dest, version):
    log = git("log", "--first-parent", "--format=%H", "--", "gradle.properties", cwd=dest).stdout.split()
    if not log:
        return None, None
    needles = version_needles(version)
    pat = [re.compile(r"(?m)^\s*[\w.]*version\s*=\s*" + re.escape(n) + r"\s*$") for n in needles]
    hit = [c for c in log if any(p.search(git("show", f"{c}:gradle.properties", cwd=dest).stdout) for p in pat)]
    if not hit:
        return None, None
    start = hit[-1]  # oldest commit (log is newest first) that set this version
    newest_hit = hit[0]
    idx = log.index(newest_hit)
    if idx == 0:
        end = git("rev-parse", "HEAD", cwd=dest).stdout.strip()
    else:
        nxt = log[idx - 1]  # commit that changed the version away
        end = git("rev-parse", f"{nxt}^1", cwd=dest).stdout.strip()
    return start, end


def rename_retry(src, dst, tries=10):
    """Windows 는 git·백신이 파일을 잠깐 잡고 있으면 이름 바꾸기가 거부된다 -> 잠시 뒤 다시"""
    for i in range(tries):
        try:
            src.rename(dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(2 + i)


def fetch_one(r, root):
    try:
        return _fetch_one(r, root)
    except Exception as e:  # 한 모드 실패가 전체를 멈추지 않게
        return f"FAIL {r['mod_key']} {type(e).__name__}: {str(e)[:200]}", None


def _fetch_one(r, root):
    """한 모드. 결과 줄(문자열)과 성공 시 폴더를 돌려준다. 받는 중에는 <폴더>.tmp 에 받고 끝나면 이름을 바꾼다"""
    dest = root / r["mod_id"] / r["version"]
    ref = r["tag"] or branch_of(r["version_basis"]) or "(default)"
    if (dest / ".fetched.json").exists():
        return f"exists {r['mod_key']}", dest
    if (dest / ".no_version_match.json").exists():
        return f"NO VERSION MATCH (earlier) {r['mod_key']} {ref}", None
    if dest.exists():
        return f"SKIP folder exists without .fetched.json {r['mod_key']}", None
    tmp = dest.parent / (dest.name + ".tmp")
    if tmp.exists():
        rename_retry(tmp, dest.parent / (dest.name + f".stale{int(time.time())}"))
    tmp.parent.mkdir(parents=True, exist_ok=True)
    if r["tag"]:
        res = git("clone", "--depth", "1", "--branch", r["tag"], r["repo"], str(tmp))
        if res.returncode != 0:
            return f"FAIL {r['mod_key']} {res.stderr.strip()[:200]}", None
        commit = git("rev-parse", "HEAD", cwd=tmp).stdout.strip()
        info = {"repo": r["repo"], "ref": r["tag"], "commit": commit, "method": "tag"}
    else:
        args = ["clone", "--filter=blob:none", "--no-checkout"]
        if ref != "(default)":
            args += ["--branch", ref]
        res = git(*args, r["repo"], str(tmp))
        if res.returncode != 0:
            return f"FAIL {r['mod_key']} {res.stderr.strip()[:200]}", None
        start, end = find_version_commit(tmp, r["version"])
        if not end:
            (tmp / ".no_version_match.json").write_text(json.dumps({"repo": r["repo"], "ref": ref}))
            rename_retry(tmp, dest)
            return f"NO VERSION MATCH {r['mod_key']} {ref}", None
        git("checkout", "-q", end, cwd=tmp)
        info = {"repo": r["repo"], "ref": ref, "commit": end, "method": "gradle.properties version range end",
                "range_start": start}
    (tmp / ".fetched.json").write_text(json.dumps(info))
    rename_retry(tmp, dest)
    return f"ok {r['mod_key']} {info['method']} {info['commit'][:10]}", dest


def main(csv_path, root, priority, workers=6):
    rows = [r for r in csv.DictReader(open(csv_path, encoding="utf-8")) if r["repo"]]
    if priority:
        rows = [r for r in rows if r["priority"] == priority]
    root.mkdir(parents=True, exist_ok=True)
    key = lambda r: (r["repo"].lower(), r["tag"] or branch_of(r["version_basis"]) or "(default)", r["version"])
    first, rest = {}, []
    for r in rows:
        (rest.append(r) if key(r) in first else first.setdefault(key(r), r))
    done = {}
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch_one, r, root): k for k, r in first.items()}
        for f in as_completed(futs):
            line, dest = f.result()
            print(line, flush=True)
            if dest:
                done[futs[f]] = dest
    for r in rest:  # 같은 저장소·ref 를 쓰는 모드는 받은 폴더를 가리킨다
        dest = root / r["mod_id"] / r["version"]
        src = done.get(key(r))
        if src and not (dest / ".fetched.json").exists():
            dest.mkdir(parents=True, exist_ok=True)
            info = dict(json.loads((src / ".fetched.json").read_text()), shared_with=str(src))
            (dest / ".fetched.json").write_text(json.dumps(info))
            print("shared", r["mod_key"], "->", src, flush=True)


if __name__ == "__main__":
    argv = sys.argv[1:]
    pr = ""
    if "--priority" in argv:
        k = argv.index("--priority")
        pr = argv[k + 1]
        del argv[k:k + 2]
    main(argv[0], Path(argv[1]), pr)
