"""Check local assets and notebook syntax without launching training or PBS jobs."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hash-data', action='store_true', help='Verify the full local research snapshot including external data.')
    args = parser.parse_args()
    errors = []
    sys.path.insert(0, str(ROOT / 'src'))
    import lss
    if not Path(lss.__file__).resolve().is_relative_to(ROOT):
        errors.append(f'lss imported outside this project: {lss.__file__}')
    from IPython.core.inputtransformer2 import TransformerManager
    transform = TransformerManager()
    notebooks = sorted(p for p in (ROOT / 'notebooks').rglob('*.ipynb')
                       if 'results' not in p.parts and '.ipynb_checkpoints' not in p.parts)
    cells = 0
    for path in notebooks:
        notebook = json.loads(path.read_text())
        for index, cell in enumerate(notebook.get('cells', [])):
            if cell.get('cell_type') != 'code':
                continue
            try:
                compile(transform.transform_cell(''.join(cell.get('source', []))), f'{path.name}:cell{index}', 'exec')
                cells += 1
            except SyntaxError as exc:
                errors.append(str(exc))
    print(f'Checked local import and {len(notebooks)} notebooks ({cells} code cells).')
    if args.hash_data:
        snapshot = ROOT / 'docs/snapshots/2026-12-12'
        inventory = json.loads((snapshot / 'inventory.json').read_text())
        expected = sum(entry['files'] for entry in inventory.values())
        checked = 0
        with gzip.open(snapshot / 'artifacts.sha256.gz', 'rt') as manifest:
            for line in manifest:
                digest, name = line.rstrip('\n').split('  ', 1)
                path = ROOT / name
                if not path.is_file():
                    errors.append(f'Missing artifact: {name}')
                elif sha256(path) != digest:
                    errors.append(f'Artifact hash mismatch: {name}')
                checked += 1
        if checked != expected:
            errors.append(f'Expected {expected} manifest entries, found {checked}')
        print(f'Checked {checked} research artifacts.')
    for error in errors[:20]:
        print(error, file=sys.stderr)
    print('PASS' if not errors else f'FAIL: {len(errors)} issue(s)')
    return bool(errors)


if __name__ == '__main__':
    raise SystemExit(main())
