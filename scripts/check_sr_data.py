"""Build and audit paired manifests; benchmark baselines do not involve learned models."""
from __future__ import annotations
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
from PIL import Image
from tomato_cv.evaluation import rgb_to_y, resize_plane, evaluate_y
from tomato_cv.io import file_sha256, save_json, write_csv
from tomato_cv.sr_data import load_rgb, aligned_hr

ROOT = Path(__file__).resolve().parents[1]


def inspect_pair(task: tuple[str, str, int, str, Path, Path]) -> dict:
    dataset, split, scale, image_id, lr_path, hr_path = task
    with Image.open(lr_path) as image:
        image.verify()
    with Image.open(lr_path) as image:
        lw, lh = image.size
    with Image.open(hr_path) as image:
        image.verify()
    with Image.open(hr_path) as image:
        hw, hh = image.size
    dh, dw = hh-lh*scale, hw-lw*scale
    if not (0 <= dh < scale and 0 <= dw < scale):
        raise ValueError(f'Bad pair {task}: HR {(hw, hh)} LR {(lw, lh)}')
    if dataset != 'DIV2K' and (dh or dw):
        raise ValueError('Benchmark HR may not be cropped to fix a mismatch')
    return {'dataset': dataset, 'split': split, 'scale': scale, 'image_id': image_id,
            'lr_path': str(lr_path.relative_to(ROOT)), 'hr_path': str(hr_path.relative_to(ROOT)),
            'lr_width': lw, 'lr_height': lh, 'hr_width': hw, 'hr_height': hh,
            'crop_bottom': dh, 'crop_right': dw,
            'lr_sha256': file_sha256(lr_path), 'hr_sha256': file_sha256(hr_path)}


def main() -> None:
    tasks = []
    base = ROOT / 'data/raw/div2k'
    for split, first, last in [('train', 1, 800), ('valid', 801, 900)]:
        for scale in [2, 3]:
            for i in range(first, last+1):
                tasks.append(('DIV2K', split, scale, f'{i:04d}',
                    base / f'DIV2K_{split}_LR_bicubic/X{scale}/{i:04d}x{scale}.png',
                    base / f'DIV2K_{split}_HR/{i:04d}.png'))
    for dataset, count in [('Set5', 5), ('Set14', 14)]:
        for scale in [2, 3]:
            for i in range(1, count+1):
                directory = ROOT / f'data/raw/benchmarks/{dataset}/image_SRF_{scale}'
                tasks.append((dataset, 'benchmark', scale, f'{i:03d}',
                    directory / f'img_{i:03d}_SRF_{scale}_LR.png',
                    directory / f'img_{i:03d}_SRF_{scale}_HR.png'))
    missing = [str(path.relative_to(ROOT)) for task in tasks for path in task[-2:] if not path.is_file()]
    if missing:
        save_json(ROOT / 'artifacts/checks/sr_data_audit.json', {'status': 'blocked', 'missing_files': sorted(set(missing))})
        raise FileNotFoundError(f'{len(set(missing))} missing SR files')
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(inspect_pair, tasks))
    # Each original HR hash must have one role, including the two scale variants.
    roles = defaultdict(set)
    for row in records:
        roles[row['hr_sha256']].add((row['dataset'], row['split']))
    overlaps = [key for key, values in roles.items() if len(values) > 1]
    if overlaps:
        raise ValueError(f'Cross-partition HR content overlap: {overlaps}')
    write_csv(ROOT / 'artifacts/manifests/sr_pairs.csv', records)
    # Coordinate fixture on real DIV2K images: average LR/bicubic disagreement is diagnostic only.
    diagnostics = []
    for row in records:
        if row['dataset'] == 'DIV2K' and row['image_id'] in ['0001', '0801']:
            lr = load_rgb(ROOT / row['lr_path']); hr = aligned_hr(load_rgb(ROOT / row['hr_path']), lr, row['scale'])
            y = rgb_to_y(lr); reference = rgb_to_y(hr)
            reconstructed = resize_plane(y, reference.shape)
            diagnostics.append({'image_id': row['image_id'], 'scale': row['scale'], **evaluate_y(reference, reconstructed, row['scale'])})
    save_json(ROOT / 'artifacts/checks/sr_data_audit.json', {'status': 'passed', 'pairs': len(records),
        'div2k_train_pairs': 1600, 'div2k_validation_pairs': 200, 'benchmark_pairs': 38,
        'cross_partition_hr_hash_overlap': 0, 'sample_alignment_diagnostics': diagnostics,
        'manifest_sha256': file_sha256(ROOT / 'artifacts/manifests/sr_pairs.csv')})
    rows = []
    for record in records:
        if record['split'] != 'benchmark':
            continue
        lr = load_rgb(ROOT / record['lr_path']); hr = load_rgb(ROOT / record['hr_path'])
        y, reference = rgb_to_y(lr), rgb_to_y(hr)
        for method in ['bilinear', 'bicubic']:
            prediction = resize_plane(y, reference.shape, method)
            rows.append({key: record[key] for key in ['dataset', 'scale', 'image_id']} | {'method': method} | evaluate_y(reference, prediction, record['scale']))
    write_csv(ROOT / 'artifacts/checks/interpolation_per_image.csv', rows)
    means = []
    for ds in ['Set5', 'Set14']:
        for scale in [2, 3]:
            for method in ['bilinear', 'bicubic']:
                subset = [x for x in rows if (x['dataset'], x['scale'], x['method']) == (ds, scale, method)]
                means.append({'dataset': ds, 'scale': scale, 'method': method, 'images': len(subset),
                    'psnr_db': float(np.mean([x['psnr_db'] for x in subset])), 'ssim': float(np.mean([x['ssim'] for x in subset]))})
    write_csv(ROOT / 'artifacts/checks/interpolation_summary.csv', means)
    print(json.dumps(means, indent=2))


if __name__ == '__main__':
    main()
