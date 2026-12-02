"""Download declared public data only; never execute dataset-provided code."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PV = '7f7ecc7e1eaca78107e3affe7cb5abd9427e139a'
HF = '9e97599868962bd0079b8db4b7f1efa9185fa1e7'
SR = '8f6dd8c1d20cb7e8792a7177b4f6fd677633f598'


def sha256(path: Path) -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def download(url: str, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        part = path.with_suffix(path.suffix + '.part')
        for attempt in range(3):
            try:
                print('Downloading', path.name, flush=True)
                request = urllib.request.Request(url, headers={'User-Agent': 'tomato-cv-course-project/0.1'})
                with urllib.request.urlopen(request, timeout=120) as response, part.open('wb') as f:
                    expected = response.headers.get('Content-Length')
                    total = 0
                    last = 0
                    while chunk := response.read(4 * 1024 * 1024):
                        f.write(chunk)
                        total += len(chunk)
                        if total - last >= 256 * 1024 * 1024:
                            print(path.name, round(total / 1024**2), 'MiB', flush=True)
                            last = total
                if expected is not None and total != int(expected):
                    raise IOError(f'Truncated download: {total} != {expected}')
                part.replace(path)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
    return {'url': url, 'path': str(path.relative_to(ROOT)), 'bytes': path.stat().st_size, 'sha256': sha256(path)}


def extract_zip(path: Path, destination: Path, tomato_only: bool = False) -> int:
    count = 0
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            parts = PurePosixPath(info.filename).parts
            if '..' in parts or PurePosixPath(info.filename).is_absolute():
                raise ValueError(f'Unsafe archive path {info.filename}')
            if tomato_only:
                try:
                    start = parts.index('raw')
                except ValueError:
                    continue
                parts = parts[start:]
                if len(parts) != 4 or parts[1] != 'color' or not parts[2].startswith('Tomato___'):
                    continue
            target = destination.joinpath(*parts)
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError('Archive destination escape')
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or target.stat().st_size != info.file_size:
                temporary = target.with_suffix(target.suffix + '.part')
                with archive.open(info) as source, temporary.open('wb') as dest:
                    shutil.copyfileobj(source, dest)
                temporary.replace(target)
            count += 1
    print('Extracted', path.name, count, 'files', flush=True)
    return count


def plantvillage() -> list[dict]:
    archive = ROOT / 'data/downloads/PlantVillage.zip'
    records = [download(f'https://huggingface.co/datasets/mohanty/PlantVillage/resolve/{HF}/data.zip?download=true', archive)]
    records.append(download(f'https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/{PV}/leaf_grouping/leaf-map.json', ROOT / 'data/metadata/leaf-map.json'))
    extract_zip(archive, ROOT / 'data/raw/plantvillage', tomato_only=True)
    return records


def div2k() -> list[dict]:
    def one(name):
        file = ROOT / 'data/downloads' / name
        record = download('https://data.vision.ee.ethz.ch/cvl/DIV2K/' + name, file)
        extract_zip(file, ROOT / 'data/raw/div2k')
        return record
    names = [f'DIV2K_{split}_{kind}.zip' for split in ['train', 'valid'] for kind in ['HR', 'LR_bicubic_X2', 'LR_bicubic_X3']]
    with ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(one, names))


def benchmarks() -> list[dict]:
    tasks = [(ds, scale, n, kind) for ds, count in [('Set5', 5), ('Set14', 14)] for scale in [2, 3] for n in range(1, count + 1) for kind in ['LR', 'HR']]
    def one(task):
        ds, scale, n, kind = task
        relative = f'{ds}/image_SRF_{scale}/img_{n:03d}_SRF_{scale}_{kind}.png'
        return download(f'https://raw.githubusercontent.com/jbhuang0604/SelfExSR/{SR}/data/{relative}', ROOT / 'data/raw/benchmarks' / relative)
    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(one, tasks))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['plantvillage', 'div2k', 'benchmarks', 'all'], default='all')
    args = parser.parse_args()
    for name, fn in [('plantvillage', plantvillage), ('div2k', div2k), ('benchmarks', benchmarks)]:
        if args.dataset in (name, 'all'):
            records = fn()
            provenance = {'dataset': name, 'sources': records, 'revisions': {'plantvillage': PV, 'huggingface': HF, 'selfexsr': SR}, 'downloaded_at_unix': time.time()}
            metadata = ROOT / f'data/metadata/{name}_provenance.json'
            metadata.parent.mkdir(parents=True, exist_ok=True)
            metadata.write_text(json.dumps(provenance, indent=2))
            print('Completed', name, flush=True)
