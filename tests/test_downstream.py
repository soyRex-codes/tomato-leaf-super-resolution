import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms as T
from tomato_cv.downstream import canonical_image, classifier_tensor, low_resolution, output_image, paired_bootstrap, summarize_predictions, METHODS
from tomato_cv.evaluation import rgb_to_y, resize_plane


def test_clean_path_is_bit_identical_to_locked_leaf_transform():
    rng=np.random.default_rng(1)
    image=Image.fromarray(rng.integers(0,256,(261,273,3),dtype=np.uint8))
    locked=T.Compose([T.Resize((252,252),interpolation=T.InterpolationMode.BILINEAR),T.Resize((224,224),interpolation=T.InterpolationMode.BILINEAR),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
    assert torch.equal(locked(image),classifier_tensor(canonical_image(image),'imagenet'))


@pytest.mark.parametrize('scale,size',[(2,126),(3,84)])
def test_degradation_geometry_and_constant_preservation(scale,size):
    rgb=np.full((252,252,3),.4,dtype=np.float64)
    lr=low_resolution(rgb,scale)
    assert lr.shape==(size,size,3)
    assert np.allclose(lr,.4)
    y=resize_plane(rgb_to_y(lr),(252,252))
    restored=np.asarray(output_image(lr,y))
    assert restored.shape==(252,252,3)
    assert np.max(np.abs(restored.astype(float)-102))<=1


def test_degradation_antialiases_high_frequency_pattern():
    pattern=(np.indices((252,252)).sum(0)%2).astype(float)
    lr=low_resolution(np.repeat(pattern[...,None],3,axis=-1),3)
    assert np.max(np.abs(lr-.5))<.01


@pytest.mark.parametrize('scale',[1,4])
def test_invalid_scale_rejected(scale):
    with pytest.raises(ValueError):low_resolution(np.zeros((252,252,3)),scale)


def test_cluster_bootstrap_zero_effect_and_reproducibility():
    groups=['a','a','b','c','c']
    result=paired_bootstrap(groups,[0]*5)
    assert result['ci95_low_pp']==result['ci95_high_pp']==0
    assert result['clusters']==3
    a=paired_bootstrap(groups,[1,1,-1,0,0]);b=paired_bootstrap(groups,[1,1,-1,0,0])
    assert a==b
    assert a['delta_accuracy_pp']==20
    assert a['ci95_low_pp']<=20<=a['ci95_high_pp']


def test_cluster_bootstrap_keeps_linked_photos_together():
    # One group containing all images cannot acquire image-level uncertainty.
    result=paired_bootstrap(['a']*3,[1,1,-1])
    assert result['ci95_low_pp']==pytest.approx(100/3)
    assert result['ci95_high_pp']==pytest.approx(100/3)


def paired_records():
    records=[]
    for scale,method in [(0,'clean')]+[(s,m) for s in (2,3) for m in METHODS]:
        for i in range(3):
            # Bicubic misses image0; A repairs it but damages image1.
            pred=(1 if i==0 else 0) if method=='bicubic' else (1 if i==1 and method=='A' else 0)
            records.append({'path':str(i),'leaf_id':str(i),'split_group':str(i),'true_label':0,'scale':scale,'method':method,'predicted_label':pred,**{f'p_{k}':float(k==pred) for k in range(8)}})
    return records


def test_paired_summary_counts_repairs_and_new_mistakes():
    result=summarize_predictions(paired_records())
    a=next(x for x in result['paired_vs_bicubic'] if x['scale']==2 and x['method']=='A')
    assert (a['corrected'],a['introduced'],a['changed_labels'],a['delta_accuracy_pp'])==(1,1,2,0)
    b=next(x for x in result['paired_vs_bicubic'] if x['scale']==3 and x['method']=='B')
    assert b['corrected']==1 and b['introduced']==0


def test_missing_pair_rejected():
    with pytest.raises(ValueError,match='Unpaired'):summarize_predictions(paired_records()[:-1])


def test_changed_pair_identity_rejected():
    rows=paired_records();rows[-1]['split_group']='changed'
    with pytest.raises(ValueError,match='identity'):summarize_predictions(rows)


def test_invalid_probabilities_rejected():
    rows=paired_records();rows[-1]['p_0']=float('nan')
    with pytest.raises(ValueError,match='probabilities'):summarize_predictions(rows)
