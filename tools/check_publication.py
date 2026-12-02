"""Reject oversized or private/generated files in Git's tracked file list."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_TOTAL_BYTES = 15 * 1024 * 1024
BLOCKED_ROOTS = {'.venv', 'venv', 'data', 'artifacts', 'final_deliverables', '.aws', '.ssh', '.codex'}
BLOCKED_SUFFIXES = {'.pem', '.key', '.p12', '.pfx', '.pt', '.pth', '.ckpt', '.safetensors', '.onnx', '.npy', '.npz', '.zip', '.7z', '.db'}


def violations(root: Path, paths: list[str]) -> list[str]:
    errors: list[str] = []
    total = 0
    for name in paths:
        rel = Path(name)
        path = root / rel
        if rel.is_absolute() or '..' in rel.parts:
            errors.append(f'Invalid tracked path: {name}')
            continue
        if path.is_symlink():
            errors.append(f'Symlinks require explicit review: {name}')
            continue
        if not path.is_file():
            errors.append(f'Tracked file missing: {name}')
            continue
        size = path.stat().st_size
        total += size
        private_name = (rel.name == '.env' or rel.name.startswith('.env.')) and rel.name != '.env.example'
        if rel.parts[0] in BLOCKED_ROOTS or private_name or rel.suffix.lower() in BLOCKED_SUFFIXES or rel.name.endswith(('.tar.gz', '.tar.xz', '.tar.bz2')):
            errors.append(f'Excluded file is tracked: {name}')
        if size > MAX_FILE_BYTES:
            errors.append(f'File exceeds 5 MiB publication budget: {name}')
        if rel.parts[0] == 'results' and rel.parts[:2] != ('results', 'summary'):
            errors.append(f'Only curated results/summary files may be tracked: {name}')
    if total > MAX_TOTAL_BYTES:
        errors.append('Tracked files exceed the 15 MiB publication budget')
    return errors


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    process = subprocess.run(['git', 'ls-files', '-z'], cwd=root, check=True, capture_output=True)
    paths = [p.decode('utf-8') for p in process.stdout.split(b'\0') if p]
    if not paths:
        print('No tracked files; stage the proposed publication before checking.', file=sys.stderr)
        return 1
    errors = violations(root, paths)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    total = sum((root / name).stat().st_size for name in paths)
    print(f'Publication file check passed: {len(paths)} tracked files, {total:,} bytes.')
    print('This file/size check supplements a dedicated secret scan; it does not replace one.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
