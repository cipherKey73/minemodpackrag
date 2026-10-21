"""Extract English Patchouli, GuideME/AE2 Markdown and Cyclops guides.

No Java execution, code interpretation, translation, or LLM calls.
"""
import argparse
import collections
import hashlib
import html
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from .download import DATA


def english(path):
    return not any(re.fullmatch(r'_?[a-z]{2}_[a-z]{2}', p) and p.lstrip('_') != 'en_us'
                   for p in path.split('/'))


def selected(path):
    if not english(path):
        return False
    return bool(re.fullmatch(r'assets/[^/]+/lang/en_us.json', path)
                or '/patchouli_books/' in path and path.endswith('.json')
                or path.startswith(('assets/', 'guides/')) and path.endswith('.md')
                or re.fullmatch(r'data/[^/]+/info/[^/]+\.xml', path))


def clean(text, macros=None):
    text = str(text)
    for _ in range(5):
        old = text
        for key, value in (macros or {}).items():
            text = text.replace(key, str(value))
        if old == text:
            break
    text = re.sub(r'\$\((?:br2|p)\)', '\n\n', text)
    text = text.replace('$(br)', '\n').replace('$(li)', '\n- ')
    text = re.sub(r'\$\(l:([^)]*)\)(.*?)\$\(/l\)', r'\2 (guide: \1)', text, flags=re.S)
    text = re.sub(r'\$\([^)]*\)', '', text)
    text = re.sub(r'[§&][0-9a-fk-or]', '', text)
    return html.unescape(text).strip()


def markdown_text(raw):
    raw = re.sub(r'^---\s*\n.*?\n---\s*\n', '', raw, count=1, flags=re.S)
    raw = re.sub(r'<!--.*?-->', '', raw, flags=re.S)
    raw = re.sub(r'<(?:ItemLink|Recipe|RecipeFor|ItemImage)\b[^>]*\b(?:id|item|recipe)="([^"]+)"[^>]*/?>', r' `\1` ', raw)
    raw = re.sub(r'<[^>]+>', '', raw)
    return clean(raw)


def extract(overrides=None):
    resources = {}
    inventory = []
    issues = []
    raw_dir = DATA / 'raw'
    raw_dir.mkdir(exist_ok=True)

    def add(path, content, source, pack=False):
        if not selected(path) or '..' in PurePosixPath(path).parts:
            return
        text = content.decode('utf-8-sig')
        raw_path = raw_dir / source / path
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(content)
        if path in resources and resources[path]['text'] != text:
            issues.append({'source': source, 'path': path, 'issue': 'pack_override' if pack else 'resource_collision',
                           'replaced': resources[path]['source']})
        resources[path] = {'text': text, 'source': source, 'raw': str(raw_path.relative_to(DATA))}

    expected = json.loads((DATA/'manifest.json').read_text(encoding='utf8'))
    mods = [f for f in expected['files'] if f['type'] == 'mod' and f['name'].endswith('.jar')]
    for f in mods:
        jar = DATA/'mods'/f['name']
        if not jar.exists():
            inventory.append({'source': f['name'], 'status': 'missing_jar'}); continue
        with jar.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != f['hashes']['sha256']:
                raise ValueError(f'Hash mismatch: {jar.name}')
        with ZipFile(jar) as z:
            for path in z.namelist():
                if selected(path):
                    try:
                        add(path, z.read(path), jar.name)
                    except (UnicodeError, ValueError) as e:
                        issues.append({'source': jar.name, 'path': path, 'issue': str(e)})
        inventory.append({'source': jar.name, 'status': 'no_supported_english_guide'})

    if overrides:
        override_root = Path(overrides)
        # Match overrides against the official release, not arbitrary local files.
        for f in expected['files']:
            path = (f['path'].removeprefix('./')+'/'+f['name']).lstrip('/')
            resource = path.removeprefix('kubejs/').removeprefix('resourcepacks/FTB/')
            if not selected(resource):
                continue
            file = override_root/path
            if not file.exists():
                issues.append({'source': 'pack-overrides', 'path': path, 'issue': 'missing_override'}); continue
            content = file.read_bytes()
            if hashlib.sha256(content).hexdigest() != f['hashes']['sha256']:
                raise ValueError(f'Override hash mismatch: {path}')
            add(resource, content, 'pack-overrides', pack=True)

    langs = {}
    parsed = {}
    for path, r in resources.items():
        if path.endswith('.json'):
            try:
                parsed[path] = json.loads(r['text'])
                if '/lang/' in path:
                    langs.update(parsed[path])
            except ValueError as e:
                issues.append({'source': r['source'], 'path': path, 'issue': 'invalid_json: '+str(e)})

    docs = []

    def emit(path, book, title, body, fmt, suffix='', refs=None):
        if not body.strip():
            return
        r = resources[path]
        ns = path.split('/')[1]
        identity = path + '#' + suffix
        doc = dict(id=hashlib.sha256(identity.encode()).hexdigest()[:24], mod=ns,
                   book=book, title=title, text=body, format=fmt, source=r['source'],
                   path=path, raw=r['raw'], language='en_us', pack='FTB Skies 2 Aero',
                   pack_version='1.13.0', references=refs or [])
        docs.append(doc)

    def translate(value, macros=None):
        return clean(langs.get(str(value), value), macros)

    def template_text(template_path, page, seen=None):
        seen = set() if seen is None else seen
        if template_path in seen:
            return []
        seen.add(template_path)
        template = parsed.get(template_path)
        if not template:
            return []
        if template.get('processor'):
            issues.append({'path': template_path, 'issue': 'dynamic_template_processor_not_executed'})
        texts = []
        for component in template.get('components', []):
            text = component.get('text')
            if isinstance(text, str):
                if text.startswith('#'):
                    text = page.get(text[1:], '')
                if text:
                    texts.append(translate(text))
        for inc in template.get('include', []):
            name = inc.get('template', '') if isinstance(inc, dict) else inc
            if isinstance(name, str) and name:
                root = template_path.split('/templates/')[0]
                texts += template_text(root+'/templates/'+name.split(':')[-1]+'.json', page, seen)
        return texts

    for path, obj in parsed.items():
        match = re.fullmatch(r'(?:assets|data)/([^/]+)/patchouli_books/([^/]+)/en_us/(entries|categories)/(.+)\.json', path)
        if not match:
            continue
        ns, book, kind, entry = match.groups()
        settings = parsed.get(f'data/{ns}/patchouli_books/{book}/book.json', {})
        macros = settings.get('macros', {})
        title = translate(obj.get('name', entry), macros)
        body, refs = [], []
        if kind == 'categories':
            body.append(translate(obj.get('description', ''), macros))
        for p in obj.get('pages', []):
            if isinstance(p, str):
                p = {'type': 'patchouli:text', 'text': p}
            for key in ['title', 'text', 'description']:
                if p.get(key):
                    body.append(translate(p[key], macros))
            typ = p.get('type', 'patchouli:text')
            if ':' in typ and not typ.startswith('patchouli:'):
                template = path.split('/en_us/')[0]+'/en_us/templates/'+typ.split(':')[-1]+'.json'
                extra = template_text(template, p)
                body.extend(t for t in extra if t not in body)
                if template not in parsed:
                    issues.append({'path': path, 'issue': 'custom_page_static_text_only', 'type': typ})
            for key in ['recipe', 'recipe2', 'item', 'entity', 'multiblock_id']:
                if key in p:
                    refs.append({'type': key, 'value': p[key]})
            if p.get('flag'):
                body.append('Display condition: '+str(p['flag']))
        if obj.get('flag'):
            body.insert(0, 'Display condition: '+str(obj['flag']))
        if obj.get('advancement'):
            body.insert(0, 'Guide unlock: '+str(obj['advancement']))
        if refs:
            body.append('Guide references (not expanded recipes):\n'+ '\n'.join(f'- {r["type"]}: {r["value"]}' for r in refs))
        emit(path, book, title, '\n\n'.join(filter(None, body)), 'patchouli', refs=refs)

    for path, r in resources.items():
        if path.endswith('.md'):
            raw = r['text']
            # GuideME allows arbitrary resource roots (ae2guide, mi_guidebook, ...).
            known = '/guides/' in path or '/ae2guide/' in path or '/mi_guidebook/' in path
            if not known and not re.match(r'^---\s*\n[\s\S]*?\bnavigation:', raw):
                continue
            text = markdown_text(raw)
            title = re.search(r'^#\s+(.+)', text, re.M)
            title = title.group(1) if title else PurePosixPath(path).stem.replace('_', ' ')
            refs = [{'type': 'link', 'value': v} for v in re.findall(r'\]\(([^)]+)\)', raw)]
            emit(path, path.split('/')[2], title, text, 'guideme', refs=refs)
        elif re.fullmatch(r'data/[^/]+/info/[^/]+\.xml', path):
            if path == 'data/cyclopscore/info/test.xml':
                continue
            try:
                root = ET.fromstring(r['text'])
                for index, section in enumerate(root.iter('section')):
                    key = section.get('name', '')
                    body = []
                    for paragraph in section.findall('paragraph'):
                        key2 = ''.join(paragraph.itertext()).strip()
                        if key2 in langs:
                            body.append(translate(key2))
                        else:
                            issues.append({'path': path, 'issue': 'missing_english_key', 'key': key2})
                    emit(path, PurePosixPath(path).stem, translate(key), '\n\n'.join(body), 'cyclops', suffix=str(index))
            except ET.ParseError as e:
                issues.append({'path': path, 'issue': str(e)})

    from .quality import curate, write_guides
    docs, rejected = curate(docs)
    issues.extend(rejected)
    write_guides(docs)
    docs.sort(key=lambda d: (d['mod'], d['book'], d['path'], d['id']))
    with (DATA/'documents.jsonl').open('w', encoding='utf8') as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False)+'\n')
    groups = collections.defaultdict(list)
    for d in docs:
        groups[d['mod']].append(d)
    guide_dir = DATA/'guides'
    guide_dir.mkdir(exist_ok=True)
    for mod, entries in groups.items():
        content = [f'# {mod} — English in-game guides\n\nFTB Skies 2 Aero 1.13.0']
        for d in entries:
            content.append(f'## {d["title"]}\n\n{d["text"]}\n\nSource: `{d["source"]}` / `{d["path"]}`\n')
        (guide_dir/f'{mod}.md').write_text('\n\n'.join(content), encoding='utf8')
    counts = collections.Counter(d['source'] for d in docs)
    for row in inventory:
        if counts[row['source']]:
            row.update(status='extracted', documents=counts[row['source']])
    report = dict(pack_version='1.13.0', jars=len(mods), namespaces=len(groups),
                  documents=len(docs), formats=dict(collections.Counter(d['format'] for d in docs)),
                  sources=inventory, issues=issues)
    (DATA/'extraction_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k not in ['sources','issues']}))
    print('Issues:', dict(collections.Counter(i.get('issue', i.get('reason')) for i in issues)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--overrides', type=Path)
    extract(parser.parse_args().overrides)
