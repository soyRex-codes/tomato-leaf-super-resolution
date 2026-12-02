from __future__ import annotations
import numpy as np
from PIL import Image
from pathlib import Path


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB'), dtype=np.float64) / 255.0


def aligned_hr(hr: np.ndarray, lr: np.ndarray, scale: int) -> np.ndarray:
    if scale not in (2, 3):
        raise ValueError('Unsupported scale')
    height, width = lr.shape[:2]
    dh, dw = hr.shape[0] - height * scale, hr.shape[1] - width * scale
    if not (0 <= dh < scale and 0 <= dw < scale):
        raise ValueError(f'Unaligned dimensions: HR {hr.shape}, LR {lr.shape}, factor {scale}')
    return hr[:height * scale, :width * scale]


def paired_crop(lr: np.ndarray, hr: np.ndarray, scale: int, top: int, left: int, patch: int = 32) -> tuple[np.ndarray, np.ndarray]:
    hr = aligned_hr(hr, lr, scale)
    if patch < 1 or top < 0 or left < 0 or top + patch > lr.shape[0] or left + patch > lr.shape[1]:
        raise ValueError('Crop is outside LR bounds')
    return lr[top:top+patch, left:left+patch], hr[scale*top:scale*(top+patch), scale*left:scale*(left+patch)]

