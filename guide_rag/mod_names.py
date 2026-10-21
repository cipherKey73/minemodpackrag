"""Display names from the installed release's mod metadata; no name guessing."""
import json
import tomllib
from zipfile import ZipFile

from .download import DATA


def build_names():
    names = {'ftb': 'FTB Pack Guides'}
    for jar in (DATA/'mods').glob('*.jar'):
        with ZipFile(jar) as z:
            for path in ['META-INF/neoforge.mods.toml', 'META-INF/mods.toml']:
                if path in z.namelist():
                    meta = tomllib.loads(z.read(path).decode('utf-8-sig'))
                    for mod in meta.get('mods', []):
                        if mod.get('modId') and mod.get('displayName'):
                            names[mod['modId']] = mod['displayName']
                    break
            else:
                if 'fabric.mod.json' in z.namelist():
                    meta = json.loads(z.read('fabric.mod.json'))
                    names[meta['id']] = meta.get('name', meta['id'])
    (DATA/'mod_names.json').write_text(json.dumps(names, ensure_ascii=False, indent=2), encoding='utf8')
    return names


def load_names():
    path = DATA/'mod_names.json'
    return json.loads(path.read_text(encoding='utf8')) if path.exists() else build_names()


if __name__ == '__main__':
    print(f'Saved {len(build_names())} mod display names')
