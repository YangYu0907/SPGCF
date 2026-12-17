"""Obtain only the pinned upstream definitions needed for the baseline adapters."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
SOURCES = json.loads((ROOT / 'config/upstream.json').read_bytes())

def fetch(name, offline=False):
    meta = SOURCES[name]
    project = meta['repo'].removeprefix('https://github.com/')
    for rel, expected in meta['files'].items():
        dest = ROOT / 'upstream' / name / rel
        if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == expected:
            print('Verified', name, rel)
            continue
        if offline:
            raise RuntimeError(f'Absent or changed file {dest}')
        url = f"https://raw.githubusercontent.com/{project}/{meta['commit']}/{quote(rel)}"
        with urlopen(url, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError('Unexpected upstream content: ' + url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        print('Verified and stored', name, rel)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('projects', nargs='*', help='Keys from config/upstream.json')
    parser.add_argument('--offline', action='store_true', help='Validate the local copies only')
    args = parser.parse_args()
    for key in args.projects or SOURCES:
        fetch(key, args.offline)
