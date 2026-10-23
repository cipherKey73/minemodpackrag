"""Fetch mod sources listed in source_list.csv (run on the machine that keeps sources/).

Usage:
  python fetch_sources.py <source_list.csv> <sources dir> --tags      # list remote tags that contain the version; fills nothing
  python fetch_sources.py <source_list.csv> <sources dir> --fetch     # clone rows whose repo AND tag are filled

--tags   : for rows with repo (or repo_candidate) set, runs `git ls-remote --tags` and prints tags containing the
           mod version string. It does not pick one: copy the right tag into the "tag" column yourself.
--fetch  : `git clone --depth 1 --branch <tag> <repo> <sources dir>/<mod_id>/<version>` and writes
           <sources dir>/<mod_id>/<version>/.fetched.json {repo, tag, commit}. Existing folders are skipped.
Rows with empty repo or tag are skipped and reported.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path


def git(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=600)


def main(csv_path, root, mode):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    root.mkdir(parents=True, exist_ok=True)
    skipped = []
    for r in rows:
        repo = r["repo"] or (r["repo_candidate"] if mode == "--tags" else "")
        if mode == "--tags":
            if not repo:
                continue
            res = git("ls-remote", "--tags", repo)
            tags = [l.split("refs/tags/")[1].removesuffix("^{}") for l in res.stdout.splitlines() if "refs/tags/" in l]
            hits = sorted({t for t in tags if r["version"] and r["version"] in t})
            print(f"{r['mod_id']}\t{r['version']}\t{repo}\t{' '.join(hits) or '(no tag contains version)'}")
        else:
            if not (repo and r["tag"]):
                skipped.append(r["mod_key"])
                continue
            dest = root / r["mod_id"] / r["version"]
            if dest.exists():
                continue
            res = git("clone", "--depth", "1", "--branch", r["tag"], repo, str(dest))
            if res.returncode != 0:
                print("FAIL", r["mod_key"], res.stderr.strip()[:200])
                continue
            commit = git("rev-parse", "HEAD", cwd=dest).stdout.strip()
            (dest / ".fetched.json").write_text(json.dumps({"repo": repo, "tag": r["tag"], "commit": commit}))
            print("ok", r["mod_key"], commit[:10])
    if skipped:
        print(f"skipped (repo or tag empty): {len(skipped)}")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
