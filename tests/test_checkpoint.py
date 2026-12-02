from unittest.mock import patch
import random
import numpy as np
import pytest
import torch
from tomato_cv.checkpoint import load_checkpoint, save_checkpoint, seed_everything


def objects():
    model = torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.Dropout(.4), torch.nn.Linear(8, 2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=.5)
    return model, optimizer, scheduler


def step(model, optimizer, scheduler):
    x = torch.rand(4, 3) * (random.random() + float(np.random.rand()))
    optimizer.zero_grad(set_to_none=True)
    model(x).square().mean().backward(); optimizer.step(); scheduler.step()


def test_full_state_resume_matches_continuous(tmp_path):
    seed_everything(42); continuous, opt, sched = objects()
    for _ in range(8): step(continuous, opt, sched)
    seed_everything(42); interrupted, opt2, sched2 = objects()
    for _ in range(3): step(interrupted, opt2, sched2)
    path = tmp_path/'last.pt'
    save_checkpoint(path, model=interrupted, optimizer=opt2, scheduler=sched2, config={'lr': .01}, progress={'global_step': 3}, metadata={'data': 'abc'}, data_state={'next_batch': 3})
    recovered, opt3, sched3 = objects()
    info = load_checkpoint(path, model=recovered, optimizer=opt3, scheduler=sched3, expected_config={'lr': .01}, expected_metadata={'data': 'abc'})
    assert info['progress']['global_step'] == 3 and info['data_state']['next_batch'] == 3
    for _ in range(5): step(recovered, opt3, sched3)
    for key, value in continuous.state_dict().items():
        torch.testing.assert_close(value, recovered.state_dict()[key], atol=0, rtol=0)
    assert sched.state_dict() == sched3.state_dict()
    assert opt.param_groups[0]['lr'] == opt3.param_groups[0]['lr']


@pytest.mark.parametrize('mismatch', ['config', 'metadata', 'optimizer'])
def test_contract_mismatch_rejected_before_model_mutation(tmp_path, mismatch):
    model, optimizer, scheduler = objects(); path = tmp_path/'last.pt'
    save_checkpoint(path, model=model, optimizer=optimizer, scheduler=scheduler, config={'x': 1}, progress={'global_step': 0}, metadata={'data': 'A'})
    model2, optimizer2, scheduler2 = objects()
    before = {k:v.clone() for k,v in model2.state_dict().items()}
    config = {'x': 2} if mismatch == 'config' else {'x': 1}
    metadata = {'data': 'B'} if mismatch == 'metadata' else {'data': 'A'}
    if mismatch == 'optimizer': optimizer2 = torch.optim.SGD(model2.parameters(), lr=.01)
    with pytest.raises(ValueError):
        load_checkpoint(path, model=model2, optimizer=optimizer2, scheduler=scheduler2, expected_config=config, expected_metadata=metadata)
    for k,v in before.items(): torch.testing.assert_close(model2.state_dict()[k],v,atol=0,rtol=0)


def test_atomic_save_preserves_previous_file_on_write_failure(tmp_path):
    model, optimizer, scheduler = objects(); path = tmp_path/'last.pt'; path.write_bytes(b'previous checkpoint')
    with patch('tomato_cv.checkpoint.torch.save', side_effect=OSError('simulated disk failure')):
        with pytest.raises(OSError):
            save_checkpoint(path, model=model, optimizer=optimizer, scheduler=scheduler, config={}, progress={'global_step': 0}, metadata={})
    assert path.read_bytes() == b'previous checkpoint'
    assert list(tmp_path.glob('*.part')) == []
