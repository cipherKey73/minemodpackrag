"""Remove non-content pages and attribute shared-book entries to their source mod."""
import collections
import hashlib
import json
import re
import sqlite3
import tomllib
from zipfile import ZipFile
from contextlib import closing
from .download import DATA


def substantive(doc):
    if re.search(r'\btest (entry|category)\b', doc['title'], re.I):
        return False
    body = doc['text'].split('Guide references (not expanded recipes):')[0]
    lines = []
    for line in body.splitlines():
        line = line.strip()
        if line.startswith(('#', 'Display condition:', 'Guide unlock:')):
            continue
        if re.fullmatch(r'[-*]?\s*\[[^]]+\]\([^)]+\)', line):
            continue
        line = re.sub(r'`[^`]*`', '', line)
        if line == doc['title'].strip():
            continue
        lines.append(line)
    return len(re.findall(r'[A-Za-z]+', ' '.join(lines))) >= 5


def curate(docs):
    owners = {}
    for source in {d['source'] for d in docs if d['source'].endswith('.jar')}:
        with ZipFile(DATA/'mods'/source) as z:
            for path in ['META-INF/neoforge.mods.toml', 'META-INF/mods.toml']:
                if path in z.namelist():
                    mods = tomllib.loads(z.read(path).decode('utf-8-sig')).get('mods', [])
                    if len(mods)==1:
                        owners[source] = mods[0]['modId']
                    break
    kept, rejected = [], []
    for original in docs:
        d = dict(original)
        if not substantive(d):
            rejected.append({'id':d['id'], 'source':d['source'], 'title':d['title'], 'reason':'no_explanatory_body_or_test_page'})
            continue
        d.setdefault('namespace', d['mod'])
        d['mod'] = owners.get(d['source'], d['mod'])
        kept.append(d)
    return kept, rejected


def write_guides(docs):
    groups = collections.defaultdict(list)
    for d in docs:
        groups[d['mod']].append(d)
    folder = DATA/'guides'
    folder.mkdir(exist_ok=True)
    for old in folder.glob('*.md'):
        if old.stem not in groups:
            archive = DATA/'superseded_guides'/old.name
            archive.parent.mkdir(exist_ok=True)
            assert old.resolve().parent == folder.resolve()
            assert archive.resolve().parent == (DATA/'superseded_guides').resolve()
            old.replace(archive)
    for mod, entries in groups.items():
        text = [f'# {mod} — English in-game guides\n\nFTB Skies 2 Aero 1.13.0']
        text += [f'## {d["title"]}\n\n{d["text"]}\n\nSource: `{d["source"]}` / `{d["path"]}`' for d in entries]
        (folder/f'{mod}.md').write_text('\n\n'.join(text),encoding='utf8')


def main():
    path=DATA/'documents.jsonl'
    original=[json.loads(x) for x in path.read_text(encoding='utf8').splitlines()]
    docs,rejected=curate(original)
    path.write_text(''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in docs),encoding='utf8')
    write_guides(docs)
    by_id={d['id']:d for d in docs}
    with closing(sqlite3.connect(DATA/'guides.sqlite')) as db:
        for row_id,doc_id in db.execute('SELECT id,doc_id FROM chunks').fetchall():
            if doc_id not in by_id:
                db.execute('DELETE FROM chunks WHERE id=?',(row_id,))
                db.execute('DELETE FROM words WHERE rowid=?',(row_id,))
            else:
                db.execute('UPDATE chunks SET mod=? WHERE id=?',(by_id[doc_id]['mod'],row_id))
        count=db.execute('SELECT count(*) FROM chunks').fetchone()[0]
        db.executemany('UPDATE metadata SET value=? WHERE key=?',[
            (str(len(docs)),'documents'),(str(count),'chunks'),
            (hashlib.sha256(path.read_bytes()).hexdigest(),'corpus_sha256')])
        db.commit()
    (DATA/'quality_report.json').write_text(json.dumps({'removed':rejected,'documents':len(docs),'chunks':count,'groups':len({d['mod'] for d in docs})},ensure_ascii=False,indent=2),encoding='utf8')
    print(f'Removed {len(rejected)} non-content pages; {len(docs)} documents; {count} vectors')


if __name__=='__main__':
    main()
