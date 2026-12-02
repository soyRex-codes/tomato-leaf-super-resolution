"""Resolved, immutable configurations for formal runs and clearly separate smoke runs."""
from __future__ import annotations
import json
from pathlib import Path
from tomato_cv.io import file_sha256
from tomato_cv.provenance import training_metadata,fingerprints


def resolve_config(root:Path,source:dict,*,smoke:bool=False)->dict:
    cfg=dict(source)
    if cfg.get('task') not in {'classification','super_resolution'}:raise ValueError('Unknown task')
    cfg['mode']='smoke' if smoke else 'formal'
    cfg.setdefault('checkpoint_every',1000 if cfg['task']=='super_resolution' else 50)
    cfg['num_workers']=0
    cfg.setdefault('cpu_threads',2 if smoke else 4)
    if cfg['task']=='classification':
        classes=json.loads((root/'artifacts/manifests/class_to_index.json').read_text())
        if cfg.get('num_classes')!=len(classes):raise ValueError('Class count differs from locked data')
        if cfg.get('class_mapping_sha256')!=file_sha256(root/'artifacts/manifests/class_to_index.json'):raise ValueError('Class mapping mismatch')
        if cfg.get('optimizer')!='AdamW' or cfg.get('normalization') not in {'train_only','imagenet'}:raise ValueError('Unsupported classifier optimizer/normalization')
        reference=cfg['architecture'] in {'resnet18','regnet_y_400mf'}
        cfg.setdefault('batch_size',16 if reference else 32)
        cfg.setdefault('evaluation_batch_size',16)
        cfg['reference']=reference
        if reference and cfg.get('head_epochs',0)+cfg.get('finetune_epochs',0)!=cfg['epochs']:raise ValueError('Reference phase budgets do not add up')
        if smoke:
            cfg.update(epochs=2,batch_size=4,evaluation_batch_size=4,checkpoint_every=1,
                smoke_train_per_class=2,smoke_val_per_class=1)
            if reference:cfg.update(head_epochs=1,finetune_epochs=1)
    else:
        if cfg.get('scale') not in (2,3) or cfg.get('optimizer')!='Adam' or cfg.get('loss')!='MSE_Y_over_255':raise ValueError('Unsupported SR configuration')
        cache=root/'data/cache/sr_rgb/manifest.json'
        cfg.setdefault('data_backend','rgb_memmap' if cache.exists() else 'png')
        if cfg['data_backend'] not in {'rgb_memmap','png'}:raise ValueError('Unknown SR data backend')
        if cfg['data_backend']=='rgb_memmap':cfg['cache_manifest_sha256']=file_sha256(cache)
        if smoke:
            cfg.update(max_steps=4,batch_size=2,checkpoint_every=1,validation_every=2,
                smoke_train_images=4,smoke_val_images=1,smoke_val_lr_crop=32,lr_milestones=[2,3])
    for key in ['batch_size','checkpoint_every']:
        if not isinstance(cfg[key],int) or cfg[key]<1:raise ValueError(f'Invalid {key}')
    budget=cfg['epochs'] if cfg['task']=='classification' else cfg['max_steps']
    if not isinstance(budget,int) or budget<1 or cfg['learning_rate']<=0:raise ValueError('Invalid training budget/rate')
    return cfg


def runner_metadata(root:Path,device:str)->dict:
    return training_metadata(root)|{'training_backend':device,
        'runner_source_sha256':fingerprints(root,['src/tomato_cv/run_config.py','src/tomato_cv/training.py',
            'src/tomato_cv/validation.py','src/tomato_cv/run_state.py','src/tomato_cv/cached_sr.py'])}


def require_model_gates(root:Path,device:str,*,smoke:bool)->None:
    report=json.loads((root/'artifacts/checks/stage_02_readiness.json').read_text())
    if not report.get('model_pilots_passed'):raise RuntimeError('Model/pilot prerequisites have not passed')
    for check in report['checks'].values():
        if check['status']!='passed':raise RuntimeError('A model/pilot prerequisite is not passed')
        if 'evidence_sha256' not in check:continue
        path=root/check['path']
        if file_sha256(path)!=check['evidence_sha256']:raise RuntimeError('Diagnostic evidence was replaced; rerun readiness')
        evidence=json.loads(path.read_text())
        for relative,digest in evidence.get('verified_files',{}).items():
            if file_sha256(root/relative)!=digest:raise RuntimeError(f'Stale prerequisite: {relative}')
    if not smoke:
        path=root/'artifacts/checks/stage_03_readiness.json'
        if not path.exists():raise RuntimeError('Formal runner verification must pass before formal training')
        gate=json.loads(path.read_text())
        if not gate.get('formal_runners_verified'):raise RuntimeError('Formal runners have not been verified')
        for relative,digest in gate['verified_files'].items():
            if file_sha256(root/relative)!=digest:raise RuntimeError('Formal runner evidence is stale')
    if device=='cuda':
        # A Mac pass does not certify a CUDA runtime.
        models=json.loads((root/'artifacts/checks/model_checks.json').read_text())
        tiny=json.loads((root/'artifacts/checks/tiny_learning.json').read_text())
        recovery=json.loads((root/'artifacts/checks/checkpoint_recovery.json').read_text())
        if models.get('device')!='cuda' or tiny.get('device')!='cuda' or not any(x['device']=='cuda' for x in recovery['cases']):
            raise RuntimeError('Run model/learning/recovery diagnostics on this CUDA allocation first')
