"""Actual dataset QA figures; all selections use training images only."""
import csv
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'artifacts/tmp/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(ROOT / 'artifacts/tmp/cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tomato_cv.sr_data import load_rgb, aligned_hr
from tomato_cv.evaluation import rgb_to_y, resize_plane

OUT = ROOT / 'artifacts/checks'


if __name__ == '__main__':
    with (ROOT / 'artifacts/manifests/leaf_splits.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    labels = sorted({row['class_name'] for row in rows})
    figure, axes = plt.subplots(2, 4, figsize=(12, 7))
    for axis, label in zip(axes.ravel(), labels):
        row = next(row for row in rows if row['class_name'] == label and row['split'] == 'train')
        axis.imshow(load_rgb(ROOT / row['path']))
        axis.set_title(label.removeprefix('Tomato___').replace('_', ' '), fontsize=9, wrap=True)
        axis.axis('off')
    figure.suptitle('Eight retained categories: one actual training image per category')
    figure.tight_layout()
    figure.savefig(OUT / 'verified_categories.png', dpi=140)
    plt.close(figure)
    figure, axes = plt.subplots(2, 3, figsize=(10, 7))
    with (ROOT / 'artifacts/manifests/sr_pairs.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    for index, scale in enumerate([2, 3]):
        row = next(row for row in rows if row['dataset'] == 'DIV2K' and row['split'] == 'train' and row['image_id'] == '0001' and int(row['scale']) == scale)
        lr = load_rgb(ROOT / row['lr_path'])
        hr = aligned_hr(load_rgb(ROOT / row['hr_path']), lr, scale)
        # Same coordinate window in source and target, away from the image boundary.
        top, left, patch = 100, 100, 64
        low = rgb_to_y(lr)[top:top+patch, left:left+patch]
        high = rgb_to_y(hr)[scale*top:scale*(top+patch), scale*left:scale*(left+patch)]
        for axis, image, title in zip(axes[index], [low, resize_plane(low, high.shape), high], ['LR (pixel display)', 'Bicubic', 'Ground truth']):
            axis.imshow(image, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            axis.set_title(f'{scale}x: {title}')
            axis.axis('off')
    figure.suptitle('Aligned brightness crops from DIV2K training image 0001')
    figure.tight_layout(h_pad=2.5, rect=(0, 0, 1, .95))
    figure.savefig(OUT / 'sr_alignment.png', dpi=140)
    plt.close(figure)
