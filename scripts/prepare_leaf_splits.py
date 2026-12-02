"""Audit all tomato photos; fail closed when physical leaf metadata is incomplete."""
from __future__ import annotations
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from tomato_cv.io import file_sha256, save_json, write_csv
from tomato_cv.splits import UnionFind, resolve_leaf_id, assign_splits, audit_splits

ROOT = Path(__file__).resolve().parents[1]


def inspect_image(path: Path, mapping: dict) -> tuple[dict, np.ndarray]:
    with Image.open(path) as image:
        image.load()
        rgb = ImageOps.exif_transpose(image).convert('RGB')
        array = np.asarray(rgb)
        small = np.asarray(rgb.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32) / 255
        gray = np.asarray(rgb.convert('L').resize((9, 8), Image.Resampling.BILINEAR))
        bits = (gray[:, 1:] > gray[:, :-1]).ravel()
        dhash = sum(int(value) << i for i, value in enumerate(bits))
        rgb_digest = hashlib.sha256(str(array.shape).encode() + array.tobytes()).hexdigest()
        width, height = rgb.size
    try:
        leaf_id = resolve_leaf_id(path.name, path.parent.name, mapping)
        reason = ''
    except ValueError as exc:
        leaf_id, reason = '', str(exc)
    row = {'path': str(path.relative_to(ROOT)), 'class_name': path.parent.name, 'leaf_id': leaf_id,
           'file_sha256': file_sha256(path), 'rgb_sha256': rgb_digest,
           'width': width, 'height': height, 'dhash': str(dhash), 'exclusion_reason': reason}
    return row, small


def main() -> int:
    mapping = json.loads((ROOT / 'data/metadata/leaf-map.json').read_text())
    paths = sorted((ROOT / 'data/raw/plantvillage/raw/color').glob('Tomato___*/*'))
    if not paths:
        raise FileNotFoundError('Acquire PlantVillage first')
    with ThreadPoolExecutor(max_workers=6) as pool:
        inspected = list(pool.map(lambda p: inspect_image(p, mapping), paths))
    records = [r for r, _ in inspected]
    classes = sorted({r['class_name'] for r in records})
    if len(classes) != 10:
        raise ValueError(f'Expected ten categories, got {len(classes)}')
    for row in records:
        row['class_index'] = classes.index(row['class_name'])
    save_json(ROOT / 'artifacts/manifests/inventory_class_to_index.json', {name: i for i, name in enumerate(classes)})
    write_csv(ROOT / 'artifacts/manifests/leaf_inventory.csv', records)
    missing = [r for r in records if not r['leaf_id']]
    save_json(ROOT / 'artifacts/checks/leaf_mapping_coverage.json', {
        'images': len(records), 'mapped_images': len(records) - len(missing), 'unmapped_images': len(missing),
        'counts_by_class': {label: {'total': sum(r['class_name'] == label for r in records),
            'mapped': sum(r['class_name'] == label and bool(r['leaf_id']) for r in records)} for label in classes},
        'metadata_sha256': file_sha256(ROOT / 'data/metadata/leaf-map.json')})
    # Union exact duplicate content. A different class on the same pixels is an error, not a new sample.
    union = UnionFind()
    by_hash = defaultdict(list)
    for row in records:
        group = row['leaf_id'] or 'UNVERIFIED:' + row['path']
        row['split_group'] = group
        union.find(group)
        by_hash[row['rgb_sha256']].append(row)
    conflicts = []
    for rows in by_hash.values():
        if len({r['class_name'] for r in rows}) > 1:
            conflicts.append([r['path'] for r in rows])
        else:
            for row in rows[1:]:
                union.union(rows[0]['split_group'], row['split_group'])
    # Perceptual screening: 3 disjoint bit buckets ensure every Hamming-distance <=2 pair is a candidate.
    buckets = defaultdict(list)
    near_matches = []
    for i, (row, small) in enumerate(inspected):
        value = int(row['dhash'])
        candidates = set()
        keys = [(part, (value >> offset) & ((1 << length) - 1)) for part, (offset, length) in enumerate([(0, 21), (21, 21), (42, 22)])]
        for key in keys:
            candidates.update(buckets[key])
        for j in sorted(candidates):
            other, other_small = inspected[j]
            if row['rgb_sha256'] == other['rgb_sha256']:
                continue
            if (value ^ int(other['dhash'])).bit_count() > 2:
                continue
            mse = float(np.mean((small - other_small) ** 2))
            if mse <= 0.0002:
                near_matches.append({'left': other['path'], 'right': row['path'], 'mse_32_rgb': mse})
                if row['class_name'] == other['class_name']:
                    union.union(row['split_group'], other['split_group'])
                else:
                    conflicts.append([other['path'], row['path']])
        for key in keys:
            buckets[key].append(i)
    save_json(ROOT / 'artifacts/checks/near_duplicates.json', {'protocol': 'dHash64 Hamming<=2 and RGB32 MSE<=0.0002', 'pairs': near_matches})
    for row in records:
        row['split_group'] = union.find(row['split_group'])
    # User-approved scope change keeps only explicitly mapped images in eight named classes.
    scope = json.loads((ROOT / 'configs/leaf_scope.json').read_text())
    allowed = scope['classes']
    if scope['policy'] != 'verified_only' or len(allowed) != 8 or len(set(allowed)) != 8:
        raise ValueError('Unexpected scope policy; review explicitly before preparing splits')
    selected = [dict(r) for r in records if r['leaf_id'] and r['class_name'] in allowed]
    exclusions = [r for r in records if not r['leaf_id'] or r['class_name'] not in allowed]
    formal_classes = sorted(allowed)
    for row in selected:
        row['class_index'] = formal_classes.index(row['class_name'])
    for row in exclusions:
        if not row['exclusion_reason']:
            row['exclusion_reason'] = 'Category outside the approved verified-only scope'
    write_csv(ROOT / 'artifacts/manifests/leaf_exclusions.csv', exclusions)
    save_json(ROOT / 'artifacts/manifests/class_to_index.json', {name: i for i, name in enumerate(formal_classes)})
    blockers = []
    if {r['class_name'] for r in selected} != set(allowed):
        blockers.append('An approved category has no mapped data')
    if conflicts:
        blockers.append(f'{len(conflicts)} duplicate or near-duplicate pairs have conflicting labels')
    report = {'status': 'blocked' if blockers else 'passed', 'blockers': blockers,
              'conflicting_pairs': conflicts, 'source_images': len(records),
              'exact_rgb_duplicate_sets': sum(len(v) > 1 for v in by_hash.values()),
              'near_duplicate_pairs': len(near_matches), 'split_seed': 42,
              'scope': scope, 'selected_images': len(selected), 'excluded_images': len(exclusions),
              'excluded_by_class': dict(Counter(r['class_name'] for r in exclusions))}
    if not blockers:
        assigned = assign_splits(selected)
        report['split_audit'] = audit_splits(assigned)
        if assigned != assign_splits(list(reversed(selected))):
            raise RuntimeError('Split depends on input order')
        write_csv(ROOT / 'artifacts/manifests/leaf_splits.csv', assigned)
        save_json(ROOT / 'artifacts/manifests/leaf_split_lock.json', {
            'seed': 42, 'manifest_sha256': file_sha256(ROOT / 'artifacts/manifests/leaf_splits.csv'),
            'class_mapping_sha256': file_sha256(ROOT / 'artifacts/manifests/class_to_index.json'),
            'scope_sha256': file_sha256(ROOT / 'configs/leaf_scope.json'),
            'inventory_sha256': file_sha256(ROOT / 'artifacts/manifests/leaf_inventory.csv'),
            'permutation_reproducibility': 'passed'})
    else:
        # Mapped-only evidence is useful for review, but is explicitly not a training manifest.
        mapped = [r for r in records if r['leaf_id']]
        if not conflicts:
            assigned = assign_splits(mapped)
            write_csv(ROOT / 'artifacts/manifests/mapped_only_provisional_splits.csv', assigned)
            report['mapped_only_audit'] = audit_splits(assigned)
            report['mapped_only_is_formal_training_eligible'] = False
    save_json(ROOT / 'artifacts/checks/leaf_split_audit.json', report)
    print(json.dumps(report, indent=2))
    return 2 if blockers else 0


if __name__ == '__main__':
    raise SystemExit(main())
