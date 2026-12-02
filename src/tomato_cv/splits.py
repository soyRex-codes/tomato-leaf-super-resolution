"""Deterministic class-stratified assignment of indivisible leakage groups."""
from __future__ import annotations
from collections import defaultdict
import random


SPLITS = ('train', 'val', 'test')
RATIOS = (0.7, 0.1, 0.2)


class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, value: str) -> str:
        self.parent.setdefault(value, value)
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            previous = self.parent[value]
            self.parent[value] = root
            value = previous
        return root

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def resolve_leaf_id(filename: str, class_name: str, mapping: dict) -> str:
    # Mirrors the dataset's identifier normalization, but never silently fabricates a fallback ID.
    name = filename.replace('_final_masked', '').split('___')[-1].split('copy')[0]
    for suffix in ('.jpg', '.JPG', '.png', '.PNG', '.jpeg', '.JPEG'):
        name = name.replace(suffix, '')
    candidates = {x for x in mapping.get(name.strip().lower(), []) if x.startswith(class_name + ':::')}
    if len(candidates) != 1:
        raise ValueError(f'Unknown or ambiguous physical leaf: {class_name}/{filename}')
    return candidates.pop()


def assign_splits(records: list[dict], seed: int = 42) -> list[dict]:
    if not records:
        raise ValueError('No records to split')
    groups = defaultdict(list)
    for record in records:
        groups[record['split_group']].append(record)
    by_class = defaultdict(list)
    for key, items in groups.items():
        labels = {r['class_name'] for r in items}
        if len(labels) != 1:
            raise ValueError('Leakage group has conflicting labels')
        by_class[next(iter(labels))].append((key, items))
    assignments = {}
    for label in sorted(by_class):
        items = sorted(by_class[label])
        random.Random(f'{seed}:{label}').shuffle(items)
        # Largest first to reduce the effect of multi-image groups; seeded ties stay stable.
        items.sort(key=lambda item: len(item[1]), reverse=True)
        if len(items) < 3:
            raise ValueError(f'Insufficient independent groups for {label}')
        total = sum(len(rows) for _, rows in items)
        targets = [ratio * total for ratio in RATIOS]
        counts = [0, 0, 0]
        for key, rows in items:
            index = max(range(3), key=lambda i: targets[i] - counts[i])
            assignments[key] = SPLITS[index]
            counts[index] += len(rows)
        if min(counts) == 0:
            raise ValueError(f'A split is missing class {label}')
    return [dict(row, split=assignments[row['split_group']]) for row in sorted(records, key=lambda row: row['path'])]


def audit_splits(records: list[dict]) -> dict:
    if not records:
        raise ValueError('Cannot audit an empty split')
    for column in ('leaf_id', 'split_group', 'file_sha256', 'rgb_sha256'):
        seen = {}
        for row in records:
            value = row[column]
            if value in seen and seen[value] != row['split']:
                raise ValueError(f'Cross-split leakage in {column}: {value}')
            seen[value] = row['split']
    counts = {}
    for label in sorted({row['class_name'] for row in records}):
        counts[label] = {split: sum(r['class_name'] == label and r['split'] == split for r in records) for split in SPLITS}
        if min(counts[label].values()) == 0:
            raise ValueError(f'Missing class in a partition: {label}')
    return {'status': 'passed', 'images': len(records), 'counts_by_class': counts,
            'images_by_split': {split: sum(r['split'] == split for r in records) for split in SPLITS},
            'physical_leaves': len({r['leaf_id'] for r in records}),
            'leakage_groups': len({r['split_group'] for r in records})}
