"""Download the exact FTB release; never execute downloaded mod code."""
import concurrent.futures
import hashlib
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/ftb_skies_2_aero/1.13.0'
API = 'https://api.feed-the-beast.com/v1/modpacks/public/modpack/134/100527'


def request(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={
        'User-Agent': 'Mozilla/5.0', 'Accept': '*/*'}), timeout=90)


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = DATA / 'manifest.json'
    if not manifest.exists():
        with request(API) as response:
            manifest.write_bytes(response.read())
    release = json.loads(manifest.read_text(encoding='utf8'))
    assert release['name'] == '1.13.0' and release['parent'] == 134
    files = [f for f in release['files'] if f['type'] == 'mod' and f['name'].endswith('.jar')]
    folder = DATA / 'mods'
    folder.mkdir(exist_ok=True)

    def fetch(f):
        name = f['name']
        if Path(name).name != name:
            raise ValueError(name)
        dest = folder / name
        expected = f['hashes']['sha256']
        if dest.exists() and hashlib.file_digest(dest.open('rb'), 'sha256').hexdigest() == expected:
            return {'name': name, 'status': 'cached'}
        errors = []
        for url in [*f.get('mirrors', []), f['url']]:
            for attempt in range(2):
                try:
                    with request(url) as response:
                        body = response.read()
                    if hashlib.sha256(body).hexdigest() != expected:
                        raise ValueError('SHA256 mismatch')
                    dest.write_bytes(body)
                    return {'name': name, 'status': 'downloaded'}
                except Exception as e:
                    errors.append(str(e))
                    time.sleep(0.3)
        return {'name': name, 'status': 'failed', 'errors': errors}

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for result in pool.map(fetch, files):
            results.append(result)
            if len(results) % 40 == 0 or result['status'] == 'failed':
                print(f'{len(results)}/{len(files)} {result["name"]}: {result["status"]}', flush=True)
    (DATA / 'downloads.json').write_text(json.dumps(results, indent=2), encoding='utf8')
    failures = [r for r in results if r['status'] == 'failed']
    print(f'Finished: {len(results)-len(failures)}/{len(files)} verified JARs')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
