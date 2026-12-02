"""Fresh-process recovery with real augmented leaves and a mid-epoch sampler."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import time
import uuid
import torch
from torch.utils.data import Subset
from tomato_cv.checkpoint import load_checkpoint,save_checkpoint,seed_everything
from tomato_cv.datasets import LeafDataset
from tomato_cv.io import save_json
from tomato_cv.models import LeafCNN
from tomato_cv.provenance import fingerprints,training_metadata,DATA_CONTRACT_FILES
from tomato_cv.sampling import ResumableBatchSampler,resumable_loader
from check_recovery import cpu_state,state_difference

ROOT=Path(__file__).resolve().parents[1]
CONFIG={'purpose':'real augmented training leaf recovery diagnostic','architecture':'shallow','dropout':.2,
    'optimizer':'AdamW','lr':.002,'total_steps':8,'batch_size':2,'num_workers':0,'sampler_seed':17}


def setup(device):
    dataset=LeafDataset(ROOT,'train',augment=True)
    indices=[]
    for label in range(8):
        indices += [i for i,row in enumerate(dataset.rows) if int(row['class_index'])==label][:2]
    subset=Subset(dataset,indices)
    sampler=ResumableBatchSampler(len(subset),2,seed=17)
    model=LeafCNN('shallow',dropout=.2).to(device).train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002)
    scheduler=torch.optim.lr_scheduler.StepLR(optimizer,step_size=3,gamma=.7)
    return subset,indices,sampler,model,optimizer,scheduler


def updates(device,subset,sampler,model,optimizer,scheduler,count):
    iterator=iter(resumable_loader(subset,sampler))
    history=[]
    for _ in range(count):
        x,y=next(iterator)
        digest=hashlib.sha256(x.numpy().tobytes()+y.numpy().tobytes()).hexdigest()
        optimizer.zero_grad(set_to_none=True)
        loss=torch.nn.functional.cross_entropy(model(x.to(device)),y.to(device))
        loss.backward();optimizer.step();scheduler.step()
        history.append({'input_label_sha256':digest,'loss':float(loss.detach().cpu())})
    return history


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--device',choices=['cpu','mps','cuda'],default='cpu')
    parser.add_argument('--worker',action='store_true');parser.add_argument('--checkpoint',type=Path);parser.add_argument('--result',type=Path)
    args=parser.parse_args();torch.set_num_threads(2)
    if args.device=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable')
    if args.worker:
        seed_everything(999)
        subset,indices,sampler,model,optimizer,scheduler=setup(args.device)
        info=load_checkpoint(args.checkpoint,model=model,optimizer=optimizer,scheduler=scheduler,
            expected_config=CONFIG,expected_metadata=training_metadata(ROOT))
        assert info['data_state']['subset_indices']==indices
        sampler.load_state_dict(info['data_state']['sampler'])
        history=updates(args.device,subset,sampler,model,optimizer,scheduler,5)
        torch.save({'model':cpu_state(model.state_dict()),'optimizer':cpu_state(optimizer.state_dict()),
            'scheduler':scheduler.state_dict(),'history':history,'sampler':sampler.state_dict()},args.result)
    else:
        directory=ROOT/'artifacts/diagnostics'/f'data_recovery_{time.strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:6]}'
        directory.mkdir(parents=True)
        report={'status':'passed','diagnostic_only':True,'fresh_process_resume':True,
            'real_training_leaves':16,'augmentation':True,'num_workers':0,'cases':[],'directory':str(directory.relative_to(ROOT))}
        for device in list(dict.fromkeys(['cpu',args.device])):
            seed_everything(42);subset,indices,sampler,model,opt,sched=setup(device)
            continuous=updates(device,subset,sampler,model,opt,sched,8)
            expected_model=cpu_state(model.state_dict());expected_opt=cpu_state(opt.state_dict());expected_sched=sched.state_dict()
            del model,opt,sched
            seed_everything(42);subset,indices,sampler,model,opt,sched=setup(device)
            prefix=updates(device,subset,sampler,model,opt,sched,3)
            if [r['input_label_sha256'] for r in prefix]!=[r['input_label_sha256'] for r in continuous[:3]]:
                raise RuntimeError('Pre-interruption data differed')
            path=directory/f'{device}_step3.pt';result=directory/f'{device}_recovered.pt'
            save_checkpoint(path,model=model,optimizer=opt,scheduler=sched,config=CONFIG,
                progress={'global_step':3},metadata=training_metadata(ROOT),data_state={'sampler':sampler.state_dict(),'subset_indices':indices})
            del model,opt,sched
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'--device',device,'--worker',
                '--checkpoint',str(path),'--result',str(result)],check=True)
            recovered=torch.load(result,map_location='cpu',weights_only=True)
            identical_batches=[r['input_label_sha256'] for r in continuous[3:]]==[r['input_label_sha256'] for r in recovered['history']]
            error=state_difference(expected_model,recovered['model']);opt_error=state_difference(expected_opt,recovered['optimizer'])
            state_difference(expected_sched,recovered['scheduler'])
            loss_error=max(abs(a['loss']-b['loss']) for a,b in zip(continuous[3:],recovered['history']))
            tolerance=0. if device=='cpu' else .00001
            passed=identical_batches and max(error,opt_error,loss_error)<=tolerance
            report['cases'].append({'device':device,'status':'passed' if passed else 'failed','identical_augmented_batches':identical_batches,
                'model_state_max_error':error,'optimizer_state_max_error':opt_error,'loss_max_error':loss_error,'tolerance':tolerance})
            if not passed:report['status']='failed'
            print(report['cases'][-1],flush=True)
        report['verified_files']=fingerprints(ROOT,['src/tomato_cv/models.py','src/tomato_cv/datasets.py',
            'src/tomato_cv/checkpoint.py','src/tomato_cv/sampling.py','scripts/check_data_recovery.py','scripts/check_recovery.py']+DATA_CONTRACT_FILES)
        save_json(ROOT/'artifacts/checks/data_checkpoint_recovery.json',report)
        if report['status']!='passed':raise SystemExit(1)
