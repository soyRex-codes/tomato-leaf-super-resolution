"""Compute RGB normalization from the locked training partition only."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import numpy as np
from PIL import Image
from tomato_cv.io import file_sha256, save_json

ROOT = Path(__file__).resolve().parents[1]


def moments(row: dict) -> tuple[np.ndarray, np.ndarray, int]:
    with Image.open(ROOT / row['path']) as image:
        # Same deterministic two-resize geometry used by the planned classifier.
        image = image.convert('RGB').resize((252, 252), Image.Resampling.BILINEAR).resize((224, 224), Image.Resampling.BILINEAR)
        pixels = np.asarray(image, dtype=np.float64).reshape(-1, 3) / 255
    return pixels.sum(0), np.square(pixels).sum(0), len(pixels)


if __name__ == '__main__':
    manifest = ROOT / 'artifacts/manifests/leaf_splits.csv'
    with manifest.open() as stream:
        rows = [row for row in csv.DictReader(stream) if row['split'] == 'train']
    if not rows:
        raise ValueError('No locked training images')
    total = np.zeros(3); squares = np.zeros(3); count = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for a, b, n in pool.map(moments, rows):
            total += a; squares += b; count += n
    mean = total/count
    std = np.sqrt(np.maximum(0, squares/count - mean**2))
    if (std <= 0).any():
        raise ValueError('Degenerate normalization')
    report = {'status': 'passed', 'split': 'train', 'images': len(rows), 'pixels': count,
        'mean': mean.tolist(), 'std': std.tolist(), 'geometry': 'RGB; Pillow bilinear 252x252 then 224x224; no augmentation',
        'manifest_sha256': file_sha256(manifest)}
    save_json(ROOT / 'artifacts/manifests/train_normalization.json', report)
    print(report)
