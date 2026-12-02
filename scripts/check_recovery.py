"""Compare uninterrupted updates with a checkpoint resumed in a fresh process."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import time
import uuid
import numpy as np
import torch
from tomato_cv.checkpoint import load_checkpoint, save_checkpoint, seed_everything
from tomato_cv.io import save_json, file_sha256
from tomato_cv.models import LeafCNN, FSRCNN
from tomato_cv.provenance import fingerprints,training_metadata,DATA_CONTRACT_FILES

ROOT = Path(__file__).resolve().parents[1]
CASES = ['shallow', 'deep', 'residual', 'A2', 'B2', 'A3', 'B3']


def config_for(case):
    return {'purpose': 'synthetic resume diagnostic', 'case': case, 'optimizer': 'AdamW', 'lr': .002,
            'scheduler': 'StepLR_3_gamma_0.7', 'total_steps': 12, 'dropout': .2}


def metadata():
    return training_metadata(ROOT)


def objects(case, device):
    model = LeafCNN(case, dropout=.2) if case in CASES[:3] else FSRCNN(int(case[-1]), residual=case[0] == 'B')
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=.7)
    return model, optimizer, scheduler


def updates(case, device, model, optimizer, scheduler, count):
    losses = []
    for _ in range(count):
        coefficient = .5 + random.random() + float(np.random.rand())
        if case in CASES[:3]:
            x = torch.randn(4, 3, 32, 40)*coefficient
            labels = torch.randint(8, (4,)).to(device)
            prediction = model(x.to(device))
            loss = torch.nn.functional.cross_entropy(prediction, labels)
        else:
            x = torch.rand(2, 1, 8, 9)*coefficient
            scale = int(case[-1])
            target = torch.rand(2, 1, 8*scale, 9*scale).to(device)
            if case[0] == 'B':
                prediction = model(x.to(device), bicubic=torch.full_like(target, .4))
            else:
                prediction = model(x.to(device))
            loss = (prediction-target).square().mean()
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step(); scheduler.step()
        losses.append(float(loss.detach().cpu()))
    return losses


def cpu_state(value):
    if isinstance(value, torch.Tensor): return value.detach().cpu().clone()
    if isinstance(value, dict): return {k:cpu_state(v) for k,v in value.items()}
    if isinstance(value, list): return [cpu_state(v) for v in value]
    return value


def state_difference(a, b):
    if isinstance(a, torch.Tensor):
        if a.shape != b.shape: raise AssertionError('State shape mismatch')
        return float((a.to(torch.float64)-b.to(torch.float64)).abs().max()) if a.numel() else 0.
    if isinstance(a, dict):
        if a.keys() != b.keys(): raise AssertionError('State keys mismatch')
        return max((state_difference(a[k],b[k]) for k in a), default=0.)
    if isinstance(a, (list,tuple)):
        if len(a) != len(b): raise AssertionError('State length mismatch')
        return max((state_difference(x,y) for x,y in zip(a,b)), default=0.)
    if a != b: raise AssertionError(f'Non-tensor state differs: {a} != {b}')
    return 0.


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--device', choices=['cpu','mps','cuda'], default='cpu')
    parser.add_argument('--worker', choices=CASES); parser.add_argument('--checkpoint', type=Path); parser.add_argument('--result', type=Path)
    args = parser.parse_args(); torch.set_num_threads(2)
    if args.device == 'mps' and not torch.backends.mps.is_available(): raise RuntimeError('MPS unavailable')
    if args.device == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    if args.worker:
        seed_everything(999)
        model, optimizer, scheduler = objects(args.worker, args.device)
        info = load_checkpoint(args.checkpoint, model=model, optimizer=optimizer, scheduler=scheduler,
            expected_config=config_for(args.worker), expected_metadata=metadata())
        assert info['progress']['global_step'] == 5 and info['data_state']['next_step'] == 5
        losses = updates(args.worker, args.device, model, optimizer, scheduler, 7)
        torch.save({'model': cpu_state(model.state_dict()), 'optimizer': cpu_state(optimizer.state_dict()),
            'scheduler': scheduler.state_dict(), 'losses': losses, 'resume_info': info}, args.result)
    else:
        directory = ROOT/'artifacts/diagnostics'/f'recovery_{time.strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:6]}'
        directory.mkdir(parents=True)
        report = {'status':'passed', 'diagnostic_only':True, 'fresh_process_resume':True, 'cases':[], 'directory':str(directory.relative_to(ROOT))}
        for device in list(dict.fromkeys(['cpu',args.device])):
            for case in CASES:
                seed_everything(42)
                continuous, opt, sched = objects(case, device)
                full_losses = updates(case, device, continuous, opt, sched, 12)
                expected_model = cpu_state(continuous.state_dict()); expected_opt = cpu_state(opt.state_dict()); expected_sched = sched.state_dict()
                del continuous, opt, sched
                seed_everything(42)
                interrupted, opt, sched = objects(case, device)
                updates(case, device, interrupted, opt, sched, 5)
                checkpoint = directory/f'{case}_{device}_step5.pt'
                save_checkpoint(checkpoint, model=interrupted, optimizer=opt, scheduler=sched, config=config_for(case),
                    progress={'global_step':5}, metadata=metadata(), data_state={'next_step':5, 'pipeline':'single-process synthetic batches'})
                del interrupted, opt, sched
                result_path = directory/f'{case}_{device}_recovered.pt'
                subprocess.run([sys.executable, str(Path(__file__).resolve()), '--device',device,'--worker',case,
                    '--checkpoint',str(checkpoint),'--result',str(result_path)], check=True)
                recovered = torch.load(result_path, map_location='cpu', weights_only=True)
                model_error = state_difference(expected_model,recovered['model'])
                optimizer_error = state_difference(expected_opt,recovered['optimizer'])
                state_difference(expected_sched,recovered['scheduler'])
                loss_error = max(abs(a-b) for a,b in zip(full_losses[5:],recovered['losses']))
                tolerance = 0. if device == 'cpu' else .00001
                passed = max(model_error,optimizer_error,loss_error) <= tolerance
                report['cases'].append({'case':case,'device':device,'status':'passed' if passed else 'failed',
                    'max_model_state_error':model_error,'max_optimizer_state_error':optimizer_error,
                    'max_continuation_loss_error':loss_error,'tolerance':tolerance,'restored_rng':recovered['resume_info']['restored_rng']})
                if not passed: report['status'] = 'failed'
                print(device, case, report['cases'][-1], flush=True)
        report['verified_files']=fingerprints(ROOT,['src/tomato_cv/models.py','src/tomato_cv/checkpoint.py','scripts/check_recovery.py']+DATA_CONTRACT_FILES)
        save_json(ROOT/'artifacts/checks/checkpoint_recovery.json', report)
        if report['status'] != 'passed': raise SystemExit(1)
