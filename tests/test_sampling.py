import pytest
import torch
from tomato_cv.sampling import ResumableBatchSampler,resumable_loader


def test_mid_epoch_order_resume_and_private_rng():
    sampler=ResumableBatchSampler(17,4)
    rng=torch.get_rng_state().clone()
    iterator=iter(sampler);first=next(iterator);second=next(iterator)
    state=sampler.state_dict();rest=list(iterator)
    recovered=ResumableBatchSampler(17,4);recovered.load_state_dict(state)
    assert list(recovered)==rest
    assert sorted(first+second+sum(rest,[]))==list(range(17))
    torch.testing.assert_close(torch.get_rng_state(),rng,atol=0,rtol=0)


def test_worker_prefetch_and_corrupt_state_rejected():
    sampler=ResumableBatchSampler(10,2)
    with pytest.raises(ValueError):resumable_loader(list(range(10)),sampler,num_workers=2)
    state=sampler.state_dict();state['cursor']=1
    with pytest.raises(ValueError):sampler.load_state_dict(state)
    state=sampler.state_dict();state['order']=list(reversed(state['order']))
    with pytest.raises(ValueError):sampler.load_state_dict(state)


def test_drop_last_and_epoch_reset():
    sampler=ResumableBatchSampler(10,4,drop_last=True)
    first=list(sampler);assert len(first)==2 and len(sampler)==0
    sampler.start_epoch(1);assert list(sampler)!=first
