"""Immutable release of validation-selected formal checkpoints before final scoring."""
from __future__ import annotations
import json
from pathlib import Path
from datetime import datetime,timezone
import torch
from tomato_cv.io import file_sha256
from tomato_cv.run_state import json_numbers
from tomato_cv.run_config import runner_metadata
from tomato_cv.checkpoint import config_hash


def load_evaluation_checkpoint(root:Path,path:Path,device:str):
    from tomato_cv.training import create_model
    payload=torch.load(path,map_location='cpu',weights_only=True)
    cfg=payload['config']
    if payload['config_sha256']!=config_hash(cfg):raise ValueError('Checkpoint config integrity failed')
    if payload['metadata']!=runner_metadata(root,payload['metadata']['training_backend']):raise ValueError('Data or runner source/version differs from checkpoint')
    model=create_model(cfg).to(device)
    model.load_state_dict(payload['model'],strict=True);model.eval()
    return model,cfg,payload


def require_released(root:Path,checkpoint:Path,release:Path|None,task:str):
    if release is None:raise ValueError('Final test/benchmark scoring requires an explicit frozen release')
    document=json.loads(release.read_text())
    if document.get('schema_version')!=1:raise ValueError('Unsupported release schema')
    digest=file_sha256(checkpoint)
    if not any(x['checkpoint_sha256']==digest and x['task']==task for x in document['models']):
        raise ValueError('Checkpoint is not included in this frozen release')


def freeze_release(root:Path,runs:list[Path],destination:Path)->dict:
    if destination.exists():raise FileExistsError('A release cannot be overwritten')
    models=[]
    for run in runs:
        run=run.resolve()
        if not run.is_relative_to(root.resolve()):raise ValueError('Run outside project')
        summary=json.loads((run/'summary.json').read_text());cfg=json.loads((run/'config.json').read_text())
        if summary['mode']!='formal' or cfg['mode']!='formal' or summary['status']!='completed':raise ValueError('Only completed formal runs can be released')
        if summary.get('test_or_benchmark_used_for_selection') is not False:raise ValueError('Selection partition is not validated')
        path=run/'best.pt';digest=file_sha256(path)
        if summary['best_sha256']!=digest:raise ValueError('Selected checkpoint hash mismatch')
        _,loaded,payload=load_evaluation_checkpoint(root,path,'cpu')
        if loaded!=cfg or payload['progress']['best']!=summary['best']:raise ValueError('Summary/checkpoint selection mismatch')
        models.append({'task':cfg['task'],'run_id':cfg['run_id'],'seed':cfg['seed'],
            'checkpoint':str(path.relative_to(root)),'checkpoint_sha256':digest,'validation_selection':summary['best'],
            'scale':cfg.get('scale'),'residual':cfg.get('residual')})
    classifiers=[m for m in models if m['task']=='classification']
    selected=[]
    if classifiers:
        selected.append(sorted(classifiers,key=lambda m:(-float(m['validation_selection']['val_accuracy']),
            float(m['validation_selection']['val_loss']),m['run_id'],m['seed']))[0])
    selected += [m for m in models if m['task']=='super_resolution']
    if not selected:raise ValueError('Empty release')
    identities=[(m['task'],m['run_id'],m['seed']) for m in selected]
    if len(set(identities))!=len(identities):raise ValueError('Duplicate run identity; choose one completed run explicitly')
    document={'schema_version':1,'frozen_at_utc':datetime.now(timezone.utc).isoformat(),
        'selection_basis':'validation_only','models':selected,'classification_candidates':classifiers}
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('x') as stream:json.dump(json_numbers(document),stream,indent=2)
    return document
