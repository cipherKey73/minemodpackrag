"""Build the list of mod sources to fetch (read-only; nothing is downloaded here).

Usage: python make_source_list.py <mods.jsonl> <out.csv> [--priority mod1,mod2,...]

Columns: priority, mod_id, version, mod_key, jar, license, display_url, issue_tracker_url,
         repo_candidate (issue_tracker_url or display_url with the /issues... tail removed, github/gitlab only),
         repo, tag   <- left empty: fill/approve, then run fetch_sources.py
"""
import csv
import json
import re
import sys

REPO = re.compile(r"^(https://(?:github\.com|gitlab\.com)/[^/]+/[^/#?]+)")


def candidate(*urls):
    for u in urls:
        if u:
            m = REPO.match(u.strip())
            if m:
                return m.group(1).removesuffix(".git")
    return ""


def main(src, out, priority):
    rows, seen = [], set()
    for line in open(src, encoding="utf-8"):
        m = json.loads(line)
        if m["mod_key"] in seen:
            continue
        seen.add(m["mod_key"])
        rows.append({
            "priority": 1 if m["mod_id"] in priority else 2,
            "mod_id": m["mod_id"], "version": m["version"], "mod_key": m["mod_key"], "jar": m["jar"],
            "license": m.get("license") or "", "display_url": m.get("display_url") or "",
            "issue_tracker_url": m.get("issue_tracker_url") or "",
            "repo_candidate": candidate(m.get("issue_tracker_url"), m.get("display_url")),
            "repo": "", "tag": "",
        })
    rows.sort(key=lambda r: (r["priority"], r["mod_id"]))
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    p1 = sum(r["priority"] == 1 for r in rows)
    rc = sum(bool(r["repo_candidate"]) for r in rows)
    print(f"mods {len(rows)}, priority-1 {p1}, with repo candidate {rc} -> {out}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    pr = set()
    if "--priority" in argv:
        k = argv.index("--priority")
        pr = set(argv[k + 1].split(","))
        del argv[k:k + 2]
    main(argv[0], argv[1], pr)
