"""Synthetic PNG/cache parity tests; a prepared real-data cache is optional."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from tomato_cv.cached_sr import CachedSRPatchDataset
from tomato_cv.datasets import SRPatchDataset
from tomato_cv.io import file_sha256


@pytest.fixture
def paired_backends(tmp_path, scale, index):
    rng = np.random.default_rng(1000 * scale + index)
    pixels = rng.integers(0, 256, size=(47, 53, 3), dtype=np.uint8)
    high = np.repeat(np.repeat(pixels, scale, axis=0), scale, axis=1)
    cache = tmp_path / 'data/cache/sr_rgb'
    cache.mkdir(parents=True)
    entries = {}
    paths = {}
    for kind, array in [('lr', pixels), ('hr', high)]:
        path = tmp_path / f'data/raw/{kind}.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(path)
        relative = str(path.relative_to(tmp_path))
        cached = cache / f'{kind}.npy'
        np.save(cached, array, allow_pickle=False)
        entries[relative] = {'source_sha256': file_sha256(path), 'cache_file': cached.name,
                             'cache_sha256': file_sha256(cached), 'shape': list(array.shape)}
        paths[kind] = relative
    row = {'dataset': 'DIV2K', 'split': 'train', 'scale': scale, 'lr_width': 53, 'lr_height': 47,
           'lr_path': paths['lr'], 'hr_path': paths['hr'],
           'lr_sha256': entries[paths['lr']]['source_sha256'], 'hr_sha256': entries[paths['hr']]['source_sha256']}
    manifest = tmp_path / 'artifacts/manifests/sr_pairs.csv'
    manifest.parent.mkdir(parents=True)
    with manifest.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        # The loader enforces an 800-record training contract. Repeated synthetic
        # records exercise its boundary indexes without acquiring real data.
        writer.writerows([row] * 800)
    (cache / 'manifest.json').write_text(json.dumps({'sr_pairs_sha256': file_sha256(manifest), 'files': entries}))
    return SRPatchDataset(tmp_path, scale, augment=True), CachedSRPatchDataset(tmp_path, scale, augment=True)


@pytest.mark.parametrize('scale', [2, 3])
@pytest.mark.parametrize('index', [0, 17, 217, 799])
def test_cached_pixels_augmentation_shortcut_and_rng_are_exact(paired_backends, scale, index):
    original, cached = paired_backends
    try:
        torch.manual_seed(142 + index)
        a = original[index]
        state_a = torch.get_rng_state().clone()
        torch.manual_seed(142 + index)
        b = cached[index]
        state_b = torch.get_rng_state().clone()
        for key in a:
            torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
        torch.testing.assert_close(state_a, state_b, atol=0, rtol=0)
    finally:
        for array in cached.maps.values():
            array._mmap.close()
