"""Thin command interfaces; numerical implementation stays in importable modules."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import time
import uuid
import numpy as np
import torch
from tomato_cv.training import run_training,classifier_datasets,_device_ready
from tomato_cv.release import load_evaluation_checkpoint,require_released
from tomato_cv.validation import evaluate_classifier,evaluate_sr
from tomato_cv.io import save_json,write_csv,file_sha256
from tomato_cv.run_state import json_numbers


def select_device(name):
    if name!='auto':return name
    return 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')


def train_main(task:str,root:Path):
    parser=argparse.ArgumentParser(description=f'Train {task} with validation-only selection')
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto')
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--run-dir',type=Path);parser.add_argument('--resume',type=Path)
    parser.add_argument('--stop-after-steps',type=int)
    args=parser.parse_args();cfg=json.loads(args.config.read_text())
    if cfg['task']!=task:raise ValueError('Wrong task configuration')
    path=run_training(root,cfg,select_device(args.device),smoke=args.smoke,run_dir=args.run_dir,
        resume=args.resume,stop_after_steps=args.stop_after_steps)
    print(path)


def evaluate_main(task:str,root:Path):
    parser=argparse.ArgumentParser(description=f'Evaluate {task}; final scoring needs a frozen release')
    parser.add_argument('--checkpoint',type=Path,required=True);parser.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto')
    parser.add_argument('--release',type=Path);parser.add_argument('--output',type=Path)
    if task=='classification':parser.add_argument('--split',choices=['train','val','test'],default='val')
    else:
        parser.add_argument('--dataset',choices=['DIV2K','Set5','Set14'],default='DIV2K')
        parser.add_argument('--save-images',action='store_true')
    args=parser.parse_args();device=select_device(args.device);_device_ready(device);torch.set_num_threads(2)
    checkpoint=args.checkpoint.resolve()
    # Inspect mode/task before creating output or opening a final dataset.
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True);cfg=payload['config']
    if cfg['task']!=task:raise ValueError('Checkpoint task mismatch')
    final=(args.split=='test') if task=='classification' else args.dataset!='DIV2K'
    if final:
        if cfg['mode']=='smoke':raise ValueError('Smoke checkpoints are not final project models')
        require_released(root,checkpoint,args.release,task)
    model,cfg,_=load_evaluation_checkpoint(root,checkpoint,device)
    output=(args.output or root/f'artifacts/evaluations/{cfg["run_id"]}_{time.strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:6]}').resolve()
    if not output.is_relative_to(root.resolve()):raise ValueError('Evaluation output outside project')
    output.mkdir(parents=True,exist_ok=False)
    if task=='classification':
        data=classifier_datasets(root,cfg,args.split)
        metrics,predictions=evaluate_classifier(model,data,device,batch_size=cfg['evaluation_batch_size'],collect_predictions=True)
    else:
        metrics,predictions=evaluate_sr(model,root,cfg,device,dataset=args.dataset,save_images=output/'images' if args.save_images else None)
        if final:
            with (root/'artifacts/checks/interpolation_per_image.csv').open() as stream:
                baselines=[r for r in csv.DictReader(stream) if r['dataset']==args.dataset and int(r['scale'])==cfg['scale']]
            comparisons={}
            for method in ['bilinear','bicubic']:
                values=[r for r in baselines if r['method']==method]
                psnr=float(np.mean([float(r['psnr_db']) for r in values]));ssim=float(np.mean([float(r['ssim']) for r in values]))
                comparisons[method]={'psnr_db':psnr,'ssim':ssim,'model_beats_psnr':metrics['psnr_db']>psnr,'model_beats_ssim':metrics['ssim']>ssim}
            metrics['baselines']=comparisons
            if args.dataset=='Set5':
                target={2:34,3:31}[cfg['scale']];metrics['required_psnr_db']=target;metrics['psnr_target_met']=metrics['psnr_db']>=target
    write_csv(output/'predictions.csv',predictions)
    save_json(output/'metrics.json',json_numbers({'task':task,'run_id':cfg['run_id'],'mode':cfg['mode'],
        'checkpoint_sha256':file_sha256(checkpoint),'device':device,'partition':args.split if task=='classification' else args.dataset,
        'checkpoint_selection':payload['progress']['best'],'metrics':metrics}))
    print(output)
