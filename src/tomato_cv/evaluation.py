"""Frozen Y-channel evaluation contract. Arrays are CPU NumPy floats in [0,1]."""
from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
from skimage.color import rgb2ycbcr, ycbcr2rgb
from skimage.metrics import structural_similarity
from skimage.transform import resize


def _finite01(image: NDArray, *, rgb: bool = False) -> NDArray:
    image = np.asarray(image)
    if not np.issubdtype(image.dtype, np.floating):
        raise TypeError('Expected float image in [0,1]; normalize decoded RGB explicitly')
    if (rgb and (image.ndim != 3 or image.shape[-1] != 3)) or (not rgb and image.ndim != 2):
        raise ValueError('Invalid image dimensions')
    if image.size == 0 or not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError('Image must be nonempty, finite and within [0,1]')
    return image.astype(np.float64, copy=False)


def rgb_to_ycbcr01(rgb: NDArray) -> NDArray:
    """Normalize ALL YCbCr code channels by 255; never use limited-range expansion."""
    return rgb2ycbcr(_finite01(rgb, rgb=True)) / 255.0


def rgb_to_y(rgb: NDArray) -> NDArray:
    return rgb_to_ycbcr01(rgb)[..., 0]


def resize_plane(plane: NDArray, shape: tuple[int, int], method: str = 'bicubic', *, downsample: bool = False) -> NDArray:
    plane = _finite01(plane)
    if method not in {'bilinear', 'bicubic'}:
        raise ValueError('Method must be bilinear or bicubic')
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError('Output shape must contain positive spatial dimensions')
    result = resize(plane, shape, order={'bilinear': 1, 'bicubic': 3}[method], mode='reflect',
                    preserve_range=True, anti_aliasing=downsample)
    return np.clip(result, 0.0, 1.0)


def reconstruct_rgb(lr_rgb: NDArray, predicted_y: NDArray) -> NDArray:
    y = _finite01(predicted_y)
    ycc = rgb_to_ycbcr01(lr_rgb)
    cb = resize_plane(ycc[..., 1], y.shape)
    cr = resize_plane(ycc[..., 2], y.shape)
    return np.clip(ycbcr2rgb(np.stack([y, cb, cr], axis=-1) * 255.0), 0, 1)


def shave(reference: NDArray, prediction: NDArray, scale: int) -> tuple[NDArray, NDArray]:
    if scale not in (2, 3):
        raise ValueError('Primary protocol supports scales 2 and 3')
    ref = _finite01(reference)
    pred = _finite01(prediction)
    if ref.shape != pred.shape:
        raise ValueError('Reference and prediction sizes must match exactly')
    if min(ref.shape) < 2 * scale + 11:
        raise ValueError('Shaved images must support an 11x11 SSIM window')
    return ref[scale:-scale, scale:-scale], pred[scale:-scale, scale:-scale]


def psnr(reference: NDArray, prediction: NDArray) -> float:
    ref, pred = _finite01(reference), _finite01(prediction)
    if ref.shape != pred.shape:
        raise ValueError('Mismatched shapes')
    mse = float(np.mean((ref - pred) ** 2, dtype=np.float64))
    return float('inf') if mse == 0 else float(10 * np.log10(1 / mse))


def evaluate_y(reference: NDArray, prediction: NDArray, scale: int) -> dict[str, float]:
    ref, pred = shave(reference, prediction, scale)
    return {'psnr_db': psnr(ref, pred), 'ssim': float(structural_similarity(ref, pred,
        data_range=1.0, channel_axis=None, gaussian_weights=True, sigma=1.5,
        use_sample_covariance=False, win_size=11, K1=0.01, K2=0.03))}

