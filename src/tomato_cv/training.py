"""Formal training loops with validation-only model selection and replayable state."""
from __future__ import annotations
import json
from pathlib import Path
import time
import uuid
import torch
from torch.utils.data import Subset
from tomato_cv.checkpoint import save_checkpoint,load_checkpoint,seed_everything
from tomato_cv.datasets import LeafDataset,SRPatchDataset
from tomato_cv.io import save_json,file_sha256
from tomato_cv.models import build_classifier,FSRCNN,set_reference_training_phase
from tomato_cv.run_config import resolve_config,runner_metadata,require_model_gates
from tomato_cv.run_state import Journal,RunLock,is_better,json_numbers,publish_best
from tomato_cv.sampling import ResumableBatchSampler,resumable_loader
from tomato_cv.validation import evaluate_classifier,evaluate_sr
from tomato_cv.cached_sr import sr_training_dataset

SCHEMAS={
 'steps':['global_step','epoch','train_loss','batch_images','lr','lr_head'],
 'validation':['global_step','epoch','val_loss','val_accuracy','val_macro_f1','val_psnr_db','val_ssim','validation_images'],
 'epochs':['global_step','epoch','online_train_loss','train_loss','train_accuracy','val_loss','val_accuracy','val_macro_f1']}


def create_model(cfg:dict,*,initial_pretraining:bool=False):
    if cfg['task']=='classification':
        return build_classifier(cfg['architecture'],cfg['num_classes'],pretrained=initial_pretraining and cfg['pretrained'],dropout=cfg['dropout'])
    return FSRCNN(cfg['scale'],residual=cfg['residual'],d=cfg['d'],s=cfg['s'],mapping_layers=cfg['mapping_layers'])


def create_optimizer(model,cfg:dict):
    if cfg['task']=='super_resolution':
        optimizer=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
        scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,milestones=cfg['lr_milestones'],gamma=cfg['lr_gamma'])
    elif cfg['reference']:
        head=list(model.fc.parameters());head_ids={id(p) for p in head}
        backbone=[p for p in model.parameters() if id(p) not in head_ids]
        optimizer=torch.optim.AdamW([{'params':backbone,'lr':cfg['backbone_learning_rate']},
            {'params':head,'lr':cfg['head_learning_rate']}],weight_decay=cfg['weight_decay'])
        def factor(epoch):
            if epoch<cfg['head_epochs']:return 1.
            import math
            progress=min(1.,(epoch-cfg['head_epochs'])/cfg['finetune_epochs'])
            return .01+.99*.5*(1+math.cos(math.pi*progress))
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda=factor)
    else:
        optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=cfg['epochs'],eta_min=cfg['learning_rate']*.01)
    return optimizer,scheduler


def classifier_datasets(root:Path,cfg:dict,split:str,*,augmented:bool=False):
    data=LeafDataset(root,split,augment=augmented,normalization=cfg['normalization'])
    if cfg['mode']=='smoke':
        if split=='test':raise ValueError('Smoke mode cannot open classifier test data')
        per_class=cfg['smoke_train_per_class'] if split=='train' else cfg['smoke_val_per_class']
        indices=[]
        for label in range(cfg['num_classes']):
            available=[i for i,row in enumerate(data.rows) if int(row['class_index'])==label]
            if len(available)<per_class:raise ValueError('Insufficient smoke examples')
            indices+=available[:per_class]
        return Subset(data,indices)
    return data


def _device_ready(device):
    if device=='mps' and not torch.backends.mps.is_available():raise RuntimeError('Metal GPU unavailable in this process')
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')


def run_training(root:Path,source:dict,device:str,*,smoke:bool=False,run_dir:Path|None=None,
                 resume:Path|None=None,stop_after_steps:int|None=None)->Path:
    root=root.resolve();_device_ready(device)
    cfg=resolve_config(root,source,smoke=smoke)
    torch.set_num_threads(cfg['cpu_threads'])
    require_model_gates(root,device,smoke=smoke)
    if stop_after_steps is not None and stop_after_steps<0:raise ValueError('Invalid stopping step')
    if resume is not None:
        resume=resume.resolve()
        if resume.name!='last.pt':raise ValueError('Resume only last.pt; best.pt is for evaluation')
        run=resume.parent
        if run_dir is not None and run_dir.resolve()!=run:raise ValueError('Resume directory mismatch')
    else:
        base='smoke_runs' if smoke else 'runs'
        run=(run_dir or root/f'artifacts/{base}/{cfg["run_id"]}_{time.strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:6]}').resolve()
    if not run.is_relative_to(root):raise ValueError('Run directory must be inside this project')
    if resume is None:run.mkdir(parents=True,exist_ok=False)
    elif not run.is_dir():raise FileNotFoundError(run)
    with RunLock(run):
        metadata=runner_metadata(root,device)
        torch.hub.set_dir(str(root/'artifacts/tmp/torchhub'))
        seed_everything(cfg['seed'])
        model=create_model(cfg,initial_pretraining=resume is None).to(device)
        optimizer,scheduler=create_optimizer(model,cfg)
        if cfg['task']=='classification':
            data=classifier_datasets(root,cfg,'train',augmented=cfg['augmentation'])
            train_eval=classifier_datasets(root,cfg,'train');val=classifier_datasets(root,cfg,'val')
        else:
            data=sr_training_dataset(root,cfg)
            if smoke:data=Subset(data,list(range(cfg['smoke_train_images'])))
        sampler=ResumableBatchSampler(len(data),cfg['batch_size'],seed=cfg['seed'])
        progress={'global_step':0,'epoch':0,'epoch_loss_sum':0.,'epoch_images':0,'best':None,'best_file':None,'last_validation_step':0}
        saved_counts=None
        if resume is not None:
            if json.loads((run/'config.json').read_text())!=cfg:raise ValueError('Run configuration differs')
            loaded=load_checkpoint(resume,model=model,optimizer=optimizer,scheduler=scheduler,expected_config=cfg,expected_metadata=metadata)
            progress=loaded['progress'];sampler.load_state_dict(loaded['data_state']['sampler']);saved_counts=loaded['data_state']['journal_counts']
        else:
            save_json(run/'config.json',cfg);save_json(run/'metadata.json',metadata)
            save_json(run/'environment.json',{'device':device,'torch':str(torch.__version__),
                'cuda_device':torch.cuda.get_device_name(0) if device=='cuda' else None,'mode':cfg['mode']})
        journal=Journal(run,SCHEMAS,saved_counts)
        def checkpoint(path):
            journal.sync()
            save_checkpoint(path,model=model,optimizer=optimizer,scheduler=scheduler,config=cfg,
                progress=json_numbers(progress),metadata=metadata,data_state={'sampler':sampler.state_dict(),'journal_counts':dict(journal.counts)})
        def commit(selected=False):
            if selected:
                relative=f'checkpoints/selected_step_{progress["global_step"]:08d}.pt'
                progress['best_file']=relative
                checkpoint(run/relative)
            checkpoint(run/'last.pt')
            if selected:publish_best(run,progress['best_file'])
        def summary(status):
            save_json(run/'summary.json',json_numbers({'status':status,'mode':cfg['mode'],'task':cfg['task'],
                'run_id':cfg['run_id'],'global_step':progress['global_step'],'completed_epochs':progress['epoch'],
                'best':progress['best'],'selected_checkpoint':progress['best_file'],
                'best_sha256':file_sha256(run/'best.pt') if progress['best_file'] else None,
                'selection_partition':'val' if cfg['task']=='classification' else 'DIV2K_valid',
                'test_or_benchmark_used_for_selection':False}))
        try:
            if resume is not None:publish_best(run,progress['best_file'])
            else:commit()
            while True:
                completed=progress['epoch']>=cfg['epochs'] if cfg['task']=='classification' else progress['global_step']>=cfg['max_steps']
                if completed:summary('completed');break
                if stop_after_steps is not None and progress['global_step']>=stop_after_steps:
                    commit();summary('paused_at_requested_step');break
                model.train()
                if cfg['task']=='classification' and cfg['reference']:
                    phase='head' if progress['epoch']<cfg['head_epochs'] else 'finetune'
                    set_reference_training_phase(model,phase)
                for batch in resumable_loader(data,sampler):
                    optimizer.zero_grad(set_to_none=True)
                    lr=optimizer.param_groups[0]['lr'];head_lr=optimizer.param_groups[-1]['lr']
                    if cfg['task']=='classification':
                        images,labels=batch;n=len(labels)
                        loss=torch.nn.functional.cross_entropy(model(images.to(device)),labels.to(device))
                    else:
                        x=batch['lr'].to(device);target=batch['hr'].to(device);n=len(x)
                        predicted=model(x,bicubic=batch['bicubic'].to(device)) if model.residual else model(x)
                        loss=(predicted-target).square().mean()
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss; last safe checkpoint retained')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
                    optimizer.step()
                    if cfg['task']=='super_resolution':scheduler.step()
                    progress['global_step']+=1;value=float(loss.detach().cpu())
                    progress['epoch_loss_sum']+=value*n;progress['epoch_images']+=n
                    journal.append('steps',{'global_step':progress['global_step'],'epoch':progress['epoch'],
                        'train_loss':value,'batch_images':n,'lr':lr,'lr_head':head_lr})
                    selected=False
                    if cfg['task']=='super_resolution' and (progress['global_step']%cfg['validation_every']==0 or progress['global_step']==cfg['max_steps']):
                        metrics,_=evaluate_sr(model,root,cfg,device)
                        candidate={'global_step':progress['global_step'],'val_psnr_db':metrics['psnr_db'],'val_ssim':metrics['ssim']}
                        journal.append('validation',{'global_step':progress['global_step'],'epoch':progress['epoch'],
                            'val_psnr_db':metrics['psnr_db'],'val_ssim':metrics['ssim'],'validation_images':metrics['images']})
                        progress['last_validation_step']=progress['global_step']
                        if is_better(cfg['task'],candidate,progress['best']):progress['best']=json_numbers(candidate);selected=True
                        model.train()
                    if selected or progress['global_step']%cfg['checkpoint_every']==0:commit(selected)
                    if cfg['task']=='super_resolution' and progress['global_step']>=cfg['max_steps']:break
                    if stop_after_steps is not None and progress['global_step']>=stop_after_steps:break
                # A pause at an epoch boundary is still saved before validation; resume finalizes it once.
                if stop_after_steps is not None and progress['global_step']>=stop_after_steps:
                    commit();summary('paused_at_requested_step');break
                if cfg['task']=='classification':
                    train,_=evaluate_classifier(model,train_eval,device,batch_size=cfg['evaluation_batch_size'])
                    valid,_=evaluate_classifier(model,val,device,batch_size=cfg['evaluation_batch_size'])
                    candidate={'global_step':progress['global_step'],'epoch':progress['epoch'],
                        'train_loss':train['loss'],'train_accuracy':train['accuracy'],
                        'val_loss':valid['loss'],'val_accuracy':valid['accuracy'],'val_macro_f1':valid['macro_f1']}
                    journal.append('epochs',candidate|{'online_train_loss':progress['epoch_loss_sum']/progress['epoch_images']})
                    journal.append('validation',{'global_step':progress['global_step'],'epoch':progress['epoch'],
                        'val_loss':valid['loss'],'val_accuracy':valid['accuracy'],'val_macro_f1':valid['macro_f1'],'validation_images':valid['images']})
                    selected=is_better(cfg['task'],candidate,progress['best'])
                    if selected:progress['best']=candidate
                    scheduler.step()
                else:selected=False
                progress['epoch']+=1;progress['epoch_loss_sum']=0.;progress['epoch_images']=0
                sampler.start_epoch(progress['epoch'])
                commit(selected)
                print(cfg['run_id'],cfg['mode'],'step',progress['global_step'],'best',progress['best'],flush=True)
            return run
        finally:journal.close()
