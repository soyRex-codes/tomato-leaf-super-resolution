from pathlib import Path
import torch
import pytest
from tomato_cv.datasets import LeafDataset, SRPatchDataset


ROOT = Path(__file__).resolve().parents[1]


def test_validation_rejects_augmentation_before_reading_data():
    with pytest.raises(ValueError): LeafDataset(ROOT, 'val', augment=True)


def test_sr_rejects_invalid_scale_before_reading_data():
    with pytest.raises(ValueError): SRPatchDataset(ROOT, 4)


@pytest.mark.integration
def test_real_sr_patch_rng_repeatability():
    dataset = SRPatchDataset(ROOT, 2)
    torch.manual_seed(42); a = dataset[0]
    torch.manual_seed(42); b = dataset[0]
    for key in a:
        torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)


@pytest.mark.integration
def test_real_leaf_validation_is_deterministic():
    dataset = LeafDataset(ROOT, 'val')
    a, label_a = dataset[0]; b, label_b = dataset[0]
    assert label_a == label_b
    torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.integration
def test_reference_normalization_preserves_the_same_image_content():
    import json
    statistics = json.loads((ROOT/'artifacts/manifests/train_normalization.json').read_text())
    custom, label_a = LeafDataset(ROOT,'val')[0]
    reference, label_b = LeafDataset(ROOT,'val',normalization='imagenet')[0]
    reconstructed_custom = custom*torch.tensor(statistics['std'])[:,None,None] + torch.tensor(statistics['mean'])[:,None,None]
    reconstructed_reference = reference*torch.tensor([.229,.224,.225])[:,None,None] + torch.tensor([.485,.456,.406])[:,None,None]
    assert label_a == label_b
    torch.testing.assert_close(reconstructed_custom,reconstructed_reference,atol=1e-6,rtol=0)
