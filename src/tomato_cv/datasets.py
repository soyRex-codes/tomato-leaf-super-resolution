"""Manifest-only data loaders. No implicit split creation or filename-based labels."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
from tomato_cv.evaluation import rgb_to_y, resize_plane
from tomato_cv.io import file_sha256


class LeafDataset(Dataset):
    def __init__(self, root: str | Path, split: str, *, augment: bool = False, normalization: str = 'train_only'):
        self.root = Path(root)
        if split not in ('train', 'val', 'test') or (augment and split != 'train'):
            raise ValueError('Augmentation is permitted only on the training partition')
        manifest = self.root / 'artifacts/manifests/leaf_splits.csv'
        lock = json.loads((self.root / 'artifacts/manifests/leaf_split_lock.json').read_text())
        if file_sha256(manifest) != lock['manifest_sha256']:
            raise ValueError('Split manifest has changed since it was locked')
        with manifest.open() as stream:
            self.rows = [row for row in csv.DictReader(stream) if row['split'] == split]
        self.class_to_index = json.loads((self.root / 'artifacts/manifests/class_to_index.json').read_text())
        if file_sha256(self.root / 'artifacts/manifests/class_to_index.json') != lock['class_mapping_sha256']:
            raise ValueError('Class mapping has changed')
        statistics = json.loads((self.root / 'artifacts/manifests/train_normalization.json').read_text())
        if statistics['manifest_sha256'] != lock['manifest_sha256']:
            raise ValueError('Normalization was computed from another manifest')
        if normalization not in {'train_only', 'imagenet'}:
            raise ValueError('Normalization must be train_only or imagenet')
        mean = statistics['mean'] if normalization == 'train_only' else [.485, .456, .406]
        std = statistics['std'] if normalization == 'train_only' else [.229, .224, .225]
        operations = [T.Resize((252, 252), interpolation=T.InterpolationMode.BILINEAR),
                      T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR)]
        if augment:
            operations += [T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                           T.RandomRotation(15, fill=tuple(round(x * 255) for x in statistics['mean'])),
                           T.ColorJitter(brightness=.1, contrast=.1)]
        operations += [T.ToTensor(), T.Normalize(mean, std)]
        self.transform = T.Compose(operations)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        label = int(row['class_index'])
        if self.class_to_index[row['class_name']] != label:
            raise ValueError('Label does not match the locked mapping')
        with Image.open(self.root / row['path']) as image:
            tensor = self.transform(image.convert('RGB'))
        return tensor, label


class SRPatchDataset(Dataset):
    """Aligned train-only patches, including a CPU-precomputed bicubic shortcut."""
    def __init__(self, root: str | Path, scale: int, *, patch: int = 32, augment: bool = True):
        self.root = Path(root)
        if scale not in (2, 3) or patch < 1:
            raise ValueError('Unsupported scale or patch size')
        self.scale, self.patch, self.augment = scale, patch, augment
        with (self.root / 'artifacts/manifests/sr_pairs.csv').open() as stream:
            self.rows = [row for row in csv.DictReader(stream) if row['dataset'] == 'DIV2K' and row['split'] == 'train' and int(row['scale']) == scale]
        if len(self.rows) != 800:
            raise ValueError('Expected 800 official training pairs at this scale')

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]; p = self.patch; f = self.scale
        width, height = int(row['lr_width']), int(row['lr_height'])
        if min(width, height) < p:
            raise ValueError('Patch is larger than the input')
        top = int(torch.randint(height-p+1, (1,)))
        left = int(torch.randint(width-p+1, (1,)))
        with Image.open(self.root / row['lr_path']) as image:
            lr = rgb_to_y(np.asarray(image.convert('RGB').crop((left, top, left+p, top+p)), dtype=np.float64)/255)
        with Image.open(self.root / row['hr_path']) as image:
            hr = rgb_to_y(np.asarray(image.convert('RGB').crop((f*left, f*top, f*(left+p), f*(top+p))), dtype=np.float64)/255)
        if self.augment:
            if bool(torch.randint(2, (1,))): lr, hr = np.flip(lr, 0), np.flip(hr, 0)
            if bool(torch.randint(2, (1,))): lr, hr = np.flip(lr, 1), np.flip(hr, 1)
            turns = int(torch.randint(4, (1,)))
            lr, hr = np.rot90(lr, turns), np.rot90(hr, turns)
        skip = resize_plane(lr, hr.shape)
        return {key: torch.from_numpy(np.array(value[None], dtype=np.float32, copy=True)) for key, value in [('lr', lr), ('hr', hr), ('bicubic', skip)]}
