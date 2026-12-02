from pathlib import Path
import pytest
import torch
from tomato_cv.datasets import SRPatchDataset
from tomato_cv.cached_sr import CachedSRPatchDataset

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.integration
@pytest.mark.parametrize('scale',[2,3])
@pytest.mark.parametrize('index',[0,17,217,799])
def test_cached_pixels_augmentation_shortcut_and_rng_are_exact(scale,index):
    original=SRPatchDataset(ROOT,scale,augment=True)
    cached=CachedSRPatchDataset(ROOT,scale,augment=True)
    torch.manual_seed(142+index);a=original[index];state_a=torch.get_rng_state().clone()
    torch.manual_seed(142+index);b=cached[index];state_b=torch.get_rng_state().clone()
    for key in a:torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
    torch.testing.assert_close(state_a,state_b,atol=0,rtol=0)
