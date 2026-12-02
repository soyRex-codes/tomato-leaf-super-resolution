"""One real batch for each partition/scale. No optimizer or model training."""
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tomato_cv.datasets import LeafDataset, SRPatchDataset
from tomato_cv.io import save_json

ROOT = Path(__file__).resolve().parents[1]


if __name__ == '__main__':
    torch.manual_seed(42)
    report = {'status': 'passed', 'classification': {}, 'super_resolution': {}}
    for split in ['train', 'val', 'test']:
        dataset = LeafDataset(ROOT, split, augment=split == 'train')
        images, labels = next(iter(DataLoader(dataset, batch_size=4, num_workers=0)))
        if images.shape != (4, 3, 224, 224) or not torch.isfinite(images).all() or labels.min() < 0 or labels.max() >= 8:
            raise RuntimeError('Invalid classifier batch')
        report['classification'][split] = {'images': len(dataset), 'batch_shape': list(images.shape), 'num_classes': len(dataset.class_to_index)}
    for scale in [2, 3]:
        dataset = SRPatchDataset(ROOT, scale)
        batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
        for key in ['lr', 'hr', 'bicubic']:
            expected = 32 if key == 'lr' else scale * 32
            value = batch[key]
            if value.shape != (2, 1, expected, expected) or value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise RuntimeError('Invalid SR batch')
        report['super_resolution'][str(scale)] = {key: list(value.shape) for key, value in batch.items()}
    save_json(ROOT / 'artifacts/checks/dataloaders.json', report)
    print(report)
