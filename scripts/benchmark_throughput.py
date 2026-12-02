"""Measure real-input update and evaluation costs; discard pilot model weights."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import statistics
import time
import torch
from torch.utils.data import DataLoader
from tomato_cv.run_config import resolve_config,require_model_gates
from tomato_cv.training import create_model,create_optimizer,classifier_datasets,_device_ready
from tomato_cv.datasets import SRPatchDataset
from tomato_cv.models import set_reference_training_phase
from tomato_cv.checkpoint import seed_everything
from tomato_cv.validation import evaluate_sr
from tomato_cv.io import save_json
from tomato_cv.cached_sr import sr_training_dataset

ROOT=Path(__file__).resolve().parents[1]


def sync(device):
    if device=='mps':torch.mps.synchronize()
    elif device=='cuda':torch.cuda.synchronize()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--device',choices=['cpu','mps','cuda'],default='mps')
    parser.add_argument('--steps',type=int,default=100);args=parser.parse_args()
    _device_ready(args.device);require_model_gates(ROOT,args.device,smoke=True)
    if args.steps<10:raise ValueError('At least ten measured steps are required')
    report={'purpose':'throughput_pilot_only','device':args.device,'measured_steps':args.steps,'runs':[]}
    cases=[('C01',None),('C03',None),('C06',None),('B01','head'),('B01','finetune'),('B02','finetune'),('S-A2',None),('S-B3',None)]
    prior=ROOT/'artifacts/checks/throughput_pilot.json'
    if prior.exists():
        old=json.loads(prior.read_text())
        if old.get('status')=='classification_completed_sr_png_probe_interrupted':
            report['runs']=old['runs'];cases=[('S-A2',None),('S-B3',None)]
    for name,phase in cases:
        source=json.loads((ROOT/f'configs/experiments/{name}.json').read_text());cfg=resolve_config(ROOT,source)
        torch.set_num_threads(cfg['cpu_threads']);seed_everything(cfg['seed'])
        torch.hub.set_dir(str(ROOT/'artifacts/tmp/torchhub'))
        model=create_model(cfg,initial_pretraining=cfg['task']=='classification' and cfg.get('pretrained',False)).to(args.device)
        optimizer,_=create_optimizer(model,cfg);model.train()
        if phase:set_reference_training_phase(model,phase)
        data=classifier_datasets(ROOT,cfg,'train',augmented=cfg.get('augmentation',False)) if cfg['task']=='classification' else sr_training_dataset(ROOT,cfg)
        loader=DataLoader(data,batch_size=cfg['batch_size'],shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(42));iterator=iter(loader)
        load_times=[];compute_times=[];total_times=[]
        for step in range(args.steps+10):
            sync(args.device);start=time.perf_counter()
            try:batch=next(iterator)
            except StopIteration:iterator=iter(loader);batch=next(iterator)
            loaded=time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            if cfg['task']=='classification':
                x,y=batch;loss=torch.nn.functional.cross_entropy(model(x.to(args.device)),y.to(args.device))
            else:
                x=batch['lr'].to(args.device);target=batch['hr'].to(args.device)
                prediction=model(x,bicubic=batch['bicubic'].to(args.device)) if model.residual else model(x)
                loss=(prediction-target).square().mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True);optimizer.step()
            sync(args.device);end=time.perf_counter()
            if step>=10:
                load_times.append(loaded-start);compute_times.append(end-loaded);total_times.append(end-start)
            if (step+1)%25==0:print(name,phase,step+1,'updates',flush=True)
        row={'run_id':name,'phase':phase,'batch_size':cfg['batch_size'],'data_backend':cfg.get('data_backend','jpeg'),
            'mean_load_seconds':statistics.mean(load_times),'mean_compute_seconds':statistics.mean(compute_times),
            'mean_update_seconds':statistics.mean(total_times),'median_update_seconds':statistics.median(total_times)}
        if cfg['task']=='classification':
            model.eval();evaluation_data=classifier_datasets(ROOT,cfg,'train')
            evaluation_loader=DataLoader(evaluation_data,batch_size=cfg['evaluation_batch_size'],num_workers=0)
            iterator=iter(evaluation_loader);sync(args.device);start=time.perf_counter();images=0
            with torch.inference_mode():
                for _ in range(20):
                    x,_=next(iterator);model(x.to(args.device));images+=len(x)
            sync(args.device);seconds=time.perf_counter()-start
            row['evaluation_seconds_per_image']=seconds/images
            total_updates=((len(data)+cfg['batch_size']-1)//cfg['batch_size'])*cfg['epochs']
            row['estimated_full_training_update_hours']=row['mean_update_seconds']*total_updates/3600
            row['estimated_epoch_evaluation_seconds']=row['evaluation_seconds_per_image']*(7982+1143)
        else:
            row['estimated_100k_update_hours']=row['mean_update_seconds']*100000/3600
        report['runs'].append(row)
        save_json(ROOT/'artifacts/checks/throughput_pilot.json',report)
        print(json.dumps(row),flush=True)
        del model,optimizer,data,loader,iterator,batch
        if args.device=='mps':torch.mps.empty_cache()
    report['status']='completed';save_json(ROOT/'artifacts/checks/throughput_pilot.json',report)
