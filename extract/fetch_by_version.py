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


def main(csv_path, root, priority):
    rows = [r for r in csv.DictReader(open(csv_path, encoding="utf-8")) if r["repo"]]
    if priority:
        rows = [r for r in rows if r["priority"] == priority]
    root.mkdir(parents=True, exist_ok=True)
    done = {}
    for r in rows:
        dest = root / r["mod_id"] / r["version"]
        ref = r["tag"] or branch_of(r["version_basis"]) or "(default)"
        key = (r["repo"].lower(), ref, r["version"])
        if (dest / ".fetched.json").exists():
            print("exists", r["mod_key"])
            continue
        if key in done:
            dest.mkdir(parents=True, exist_ok=True)
            info = dict(json.loads((done[key] / ".fetched.json").read_text()), shared_with=str(done[key]))
            (dest / ".fetched.json").write_text(json.dumps(info))
            print("shared", r["mod_key"], "->", done[key])
            continue
        if dest.exists():
            print("SKIP folder exists without .fetched.json", r["mod_key"])
            continue
        if r["tag"]:
            res = git("clone", "--depth", "1", "--branch", r["tag"], r["repo"], str(dest))
            if res.returncode != 0:
                print("FAIL", r["mod_key"], res.stderr.strip()[:200])
                continue
            commit = git("rev-parse", "HEAD", cwd=dest).stdout.strip()
            info = {"repo": r["repo"], "ref": r["tag"], "commit": commit, "method": "tag"}
        else:
            args = ["clone", "--filter=blob:none", "--no-checkout"]
            if ref != "(default)":
                args += ["--branch", ref]
            res = git(*args, r["repo"], str(dest))
            if res.returncode != 0:
                print("FAIL", r["mod_key"], res.stderr.strip()[:200])
                continue
            start, end = find_version_commit(dest, r["version"])
            if not end:
                (dest / ".no_version_match.json").write_text(json.dumps({"repo": r["repo"], "ref": ref}))
                print("NO VERSION MATCH", r["mod_key"], ref)
                continue
            git("checkout", "-q", end, cwd=dest)
            info = {"repo": r["repo"], "ref": ref, "commit": end, "method": "gradle.properties version range end",
                    "range_start": start}
        (dest / ".fetched.json").write_text(json.dumps(info))
        done[key] = dest
        print("ok", r["mod_key"], info["method"], info["commit"][:10])


if __name__ == "__main__":
    argv = sys.argv[1:]
    pr = ""
    if "--priority" in argv:
        k = argv.index("--priority")
        pr = argv[k + 1]
        del argv[k:k + 2]
    main(argv[0], Path(argv[1]), pr)
