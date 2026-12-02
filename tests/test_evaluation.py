import numpy as np
import pytest
from skimage.metrics import peak_signal_noise_ratio
from tomato_cv.evaluation import evaluate_y, psnr, rgb_to_y, rgb_to_ycbcr01, reconstruct_rgb, resize_plane
from tomato_cv.sr_data import paired_crop, aligned_hr


def test_analytic_psnr_and_independent_library():
    reference = np.full((24, 30), 0.5)
    assert np.isinf(psnr(reference, reference))
    for error, expected in [(0.1, 20), (0.01, 40)]:
        prediction = reference + error
        assert psnr(reference, prediction) == pytest.approx(expected)
        assert psnr(reference, prediction) == pytest.approx(peak_signal_noise_ratio(reference, prediction, data_range=1))


@pytest.mark.parametrize('scale', [2, 3])
def test_border_protocol_and_ssim_identity(scale):
    image = np.random.default_rng(42).uniform(0.2, 0.8, (40, 41))
    assert evaluate_y(image, image, scale)['ssim'] == pytest.approx(1)
    prediction = image.copy()
    prediction[:scale] = 0; prediction[-scale:] = 0
    prediction[:, :scale] = 0; prediction[:, -scale:] = 0
    assert np.isinf(evaluate_y(image, prediction, scale)['psnr_db'])
    prediction[15, 15] += 0.1
    assert np.isfinite(evaluate_y(image, prediction, scale)['psnr_db'])
    assert evaluate_y(image, prediction, scale)['ssim'] < 1


def test_known_y_and_color_roundtrip():
    assert rgb_to_y(np.zeros((20, 20, 3))).mean() == pytest.approx(16/255)
    assert rgb_to_y(np.ones((20, 20, 3))).mean() == pytest.approx(235/255)
    rgb = np.full((20, 22, 3), [0.8, 0.2, 0.3])
    result = reconstruct_rgb(rgb, rgb_to_y(rgb))
    np.testing.assert_allclose(result, rgb, atol=1e-12)


@pytest.mark.parametrize('method', ['bilinear', 'bicubic'])
def test_resize_constant_and_shape(method):
    result = resize_plane(np.full((9, 11), .3), (27, 33), method)
    assert result.shape == (27, 33)
    np.testing.assert_allclose(result, .3, atol=1e-12)


def test_reject_bad_metric_inputs():
    x = np.ones((20, 20)) * .5
    with pytest.raises(TypeError): rgb_to_y(np.zeros((20, 20, 3), dtype=np.uint8))
    with pytest.raises(ValueError): psnr(x, x[:, :-1])
    with pytest.raises(ValueError): evaluate_y(x, np.full_like(x, np.nan), 2)
    with pytest.raises(ValueError): evaluate_y(x, x * 3, 2)
    with pytest.raises(ValueError): evaluate_y(x, x, 4)
    with pytest.raises(ValueError): evaluate_y(x[:12], x[:12], 2)


@pytest.mark.parametrize('scale', [2, 3])
def test_crop_alignment_and_invalid_pair(scale):
    lr = np.arange(40*41).reshape(40, 41)
    hr = np.repeat(np.repeat(lr, scale, 0), scale, 1)
    a, b = paired_crop(lr, hr, scale, 2, 3, 10)
    np.testing.assert_array_equal(b[::scale, ::scale], a)
    assert b.shape == (10*scale, 10*scale)
    with pytest.raises(ValueError): paired_crop(lr, hr, scale, -1, 0)
    with pytest.raises(ValueError): aligned_hr(hr[:-1], lr, scale)

