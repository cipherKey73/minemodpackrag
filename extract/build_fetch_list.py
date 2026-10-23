"""Fill repo and tag columns of source_list.csv from the license table, then list matching tags (no download).

Usage: python build_fetch_list.py <source_list.csv> <mod_sources.csv> <supplement.csv> <out.csv>

repo : "소스 링크" from mod_sources.csv (or the supplement), only github.com / gitlab.com, only when the
       verdict allows code use (사용 가능 / 사용 가능(조건) / 개인용만). Otherwise empty.
tag  : filled only when exactly one remote tag contains the jar version string. Several or none -> empty,
       candidates go to tag_candidates for a person to pick. Private or missing repos fail ls-remote and stay empty.
The output keeps source_list.csv columns, so fetch_sources.py --fetch can read it directly.
"""
import csv
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ALLOWED = {"사용 가능", "사용 가능(조건)", "개인용만"}
REPO = re.compile(r"^(https://(?:github\.com|gitlab\.com)/[^/]+/[^/#?\s]+)")


def repo_of(url):
    m = REPO.match((url or "").strip())
    return m.group(1).removesuffix(".git") if m else ""


def remote_tags(repo):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    try:
        res = subprocess.run(["git", "ls-remote", "--tags", repo], capture_output=True, text=True,
                             timeout=120, env=env)
    except subprocess.TimeoutExpired:
        return None
    if res.returncode != 0:
        return None
    return sorted({l.split("refs/tags/")[1].removesuffix("^{}") for l in res.stdout.splitlines() if "refs/tags/" in l})


def main(src, lic_csv, sup_csv, out):
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    lic = {r["modId"]: r for r in csv.DictReader(open(lic_csv, encoding="utf-8-sig"))}
    # 보충표: jar 해시가 같은 것(같은 파일 확인)과 FTB Team Bases(사용자 확인)만. 이름만 같은 것은 사용자 확인 전이라 뺀다
    sup = {r["modId"]: r for r in csv.DictReader(open(sup_csv, encoding="utf-8-sig"))
           if r["결과"] == "찾음" and (r["근거"].startswith("Modrinth 해시 일치") or r["modId"] == "ftbteambases")}
    for r in rows:
        l = lic.get(r["mod_id"], {})
        r["verdict"] = l.get("판정", "")
        r["version_basis"] = l.get("버전 기준", "")
        link = sup.get(r["mod_id"], {}).get("소스 링크") or l.get("소스 링크") or sup.get(r["mod_id"], {}).get("소스 링크", "")
        ok = r["verdict"] in ALLOWED or (r["mod_id"] in sup and r["verdict"] != "제외")
        r["repo"] = repo_of(link) if ok else ""
        r["tag"] = ""
        r["tag_candidates"] = ""
        r["ls_remote"] = ""
    repos = sorted({r["repo"] for r in rows if r["repo"]})
    with ThreadPoolExecutor(8) as ex:
        tags = dict(zip(repos, ex.map(remote_tags, repos)))
    for r in rows:
        if not r["repo"]:
            continue
        t = tags[r["repo"]]
        if t is None:
            r["ls_remote"] = "fail"
            continue
        hits = [x for x in t if r["version"] and r["version"] in x]
        r["tag_candidates"] = " ".join(hits)
        if len(hits) == 1:
            r["tag"] = hits[0]
    cols = list(rows[0])
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    print(f"mods {n}, repo {sum(bool(r['repo']) for r in rows)}, ls-remote fail {sum(r['ls_remote']=='fail' for r in rows)}, "
          f"tag picked {sum(bool(r['tag']) for r in rows)}, several tags {sum(' ' in r['tag_candidates'] for r in rows)} -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
