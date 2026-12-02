"""Memorize fixed TRAINING-ONLY examples to diagnose actual model learning."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import time
import uuid
import torch
from tomato_cv.checkpoint import save_checkpoint, seed_everything
from tomato_cv.datasets import LeafDataset, SRPatchDataset
from tomato_cv.io import save_json, write_csv, file_sha256
from tomato_cv.models import LeafCNN, FSRCNN
from tomato_cv.provenance import fingerprints,training_metadata,DATA_CONTRACT_FILES

ROOT = Path(__file__).resolve().parents[1]


def foundation_contract():
    report = json.loads((ROOT/'artifacts/checks/stage_0_1_readiness.json').read_text())
    if report.get('stage_0_1_passed') is not True:
        raise RuntimeError('Foundation checks must pass before pilots')
    lock = json.loads((ROOT/'artifacts/manifests/leaf_split_lock.json').read_text())
    if file_sha256(ROOT/'artifacts/manifests/leaf_splits.csv') != lock['manifest_sha256']:
        raise RuntimeError('Leaf split changed')
    return training_metadata(ROOT)


def evaluate_classifier(model, x, labels):
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = float(torch.nn.functional.cross_entropy(logits, labels).cpu())
        accuracy = float((logits.argmax(1)==labels).float().mean().cpu())
    model.train()
    return {'loss':loss,'accuracy':accuracy}


def evaluate_sr(model, x, target, shortcut):
    model.eval()
    with torch.no_grad():
        output = model(x,bicubic=shortcut) if model.residual else model(x)
        loss = float((output-target).square().mean().cpu())
    model.train()
    return {'loss':loss}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--device',choices=['cpu','mps','cuda'],default='cpu')
    args=parser.parse_args(); torch.set_num_threads(2)
    if args.device == 'mps' and not torch.backends.mps.is_available(): raise RuntimeError('MPS unavailable')
    if args.device == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    config=json.loads((ROOT/'configs/pilots.json').read_text()); provenance=foundation_contract()
    output=ROOT/'artifacts/diagnostics'/f'tiny_{time.strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:6]}'
    output.mkdir(parents=True)
    report={'status':'passed','diagnostic_only':True,'device':args.device,'directory':str(output.relative_to(ROOT)),
        'classifier':{},'super_resolution':{},'config':config,'data_provenance':provenance}
    dataset=LeafDataset(ROOT,'train',augment=False)
    indices=[next(i for i,row in enumerate(dataset.rows) if int(row['class_index'])==label) for label in range(8)]
    items=[dataset[i] for i in indices]
    x=torch.stack([a for a,b in items]).to(args.device); labels=torch.tensor([b for a,b in items],device=args.device)
    save_json(output/'classification_subset.json',[dataset.rows[i] for i in indices])
    cfg=config['classifier']
    for architecture in ['shallow','deep','residual']:
        seed_everything(config['seed']); model=LeafCNN(architecture,dropout=cfg['dropout']).to(args.device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=0)
        initial=evaluate_classifier(model,x,labels); curve=[{'step':0,**initial}]; start=time.monotonic(); passed=False
        losses=[]
        for step in range(1,cfg['max_steps']+1):
            optimizer.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(model(x),labels)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite classifier loss')
            loss.backward(); optimizer.step(); losses.append({'step':step,'train_loss':float(loss.detach().cpu())})
            if step % cfg['check_every']==0 or step==cfg['max_steps']:
                final=evaluate_classifier(model,x,labels); curve.append({'step':step,**final})
                print('CLASSIFIER',architecture,step,final,flush=True)
                passed=final['accuracy']>=cfg['target_accuracy'] and final['loss']<=cfg['target_cross_entropy']
                if passed: break
        report['classifier'][architecture]={'status':'passed' if passed else 'failed','initial':initial,'final':final,
            'steps':step,'seconds':time.monotonic()-start,'examples':len(indices),'augmentation':False,'dropout':cfg['dropout']}
        write_csv(output/f'{architecture}_eval_curve.csv',curve); write_csv(output/f'{architecture}_train_loss.csv',losses)
        save_checkpoint(output/f'{architecture}_last.pt',model=model,optimizer=optimizer,scheduler=None,
            config={'task':'classification_diagnostic','architecture':architecture,**cfg},progress={'global_step':step},metadata=provenance,data_state={'fixed_training_indices':indices})
        if not passed: report['status']='failed'
        del model,optimizer
    cfg=config['super_resolution']
    for scale in [2,3]:
        seed_everything(config['seed']); dataset=SRPatchDataset(ROOT,scale,patch=cfg['patch_size'],augment=False)
        fixed=[dataset[i] for i in range(cfg['patches'])]
        batch={key:torch.stack([item[key] for item in fixed]).to(args.device) for key in fixed[0]}
        # Persist the exact sampled tensors so another run can inspect or replay this tiny task.
        torch.save({key:value.cpu() for key,value in batch.items()},output/f'sr_{scale}x_fixed_batch.pt')
        bicubic_loss=float((batch['bicubic']-batch['hr']).square().mean().cpu())
        for residual in [False,True]:
            key=f'{"B" if residual else "A"}{scale}'; seed_everything(config['seed'])
            model=FSRCNN(scale,residual=residual).to(args.device)
            optimizer=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
            initial=evaluate_sr(model,batch['lr'],batch['hr'],batch['bicubic']);curve=[{'step':0,**initial}]
            ratio=cfg['residual_loss_ratio'] if residual else cfg['direct_loss_ratio']
            threshold=min(cfg['max_mse'],initial['loss']*ratio)
            start=time.monotonic();passed=False;losses=[]
            for step in range(1,cfg['max_steps']+1):
                optimizer.zero_grad(set_to_none=True)
                predicted=model(batch['lr'],bicubic=batch['bicubic']) if residual else model(batch['lr'])
                loss=(predicted-batch['hr']).square().mean()
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite SR loss')
                loss.backward();optimizer.step();losses.append({'step':step,'train_loss':float(loss.detach().cpu())})
                if step % cfg['check_every']==0 or step==cfg['max_steps']:
                    final=evaluate_sr(model,batch['lr'],batch['hr'],batch['bicubic']);curve.append({'step':step,**final})
                    print('SR',key,step,final,'threshold',threshold,flush=True)
                    passed=final['loss']<=threshold
                    if passed:break
            report['super_resolution'][key]={'status':'passed' if passed else 'failed','initial':initial,'final':final,
                'steps':step,'seconds':time.monotonic()-start,'patches':cfg['patches'],'max_allowed_mse':threshold,
                'tiny_bicubic_mse':bicubic_loss,'note':'diagnostic raw-Y MSE on fixed training patches, not benchmark PSNR'}
            write_csv(output/f'{key}_eval_curve.csv',curve);write_csv(output/f'{key}_train_loss.csv',losses)
            save_checkpoint(output/f'{key}_last.pt',model=model,optimizer=optimizer,scheduler=None,
                config={'task':'sr_diagnostic','scale':scale,'residual':residual,**cfg},progress={'global_step':step},metadata=provenance,data_state={'fixed_batch':f'sr_{scale}x_fixed_batch.pt'})
            if not passed:report['status']='failed'
            del model,optimizer
    report['verified_files']=fingerprints(ROOT,['src/tomato_cv/models.py','src/tomato_cv/datasets.py',
        'src/tomato_cv/checkpoint.py','scripts/check_tiny_learning.py','configs/pilots.json']+DATA_CONTRACT_FILES)
    save_json(ROOT/'artifacts/checks/tiny_learning.json',report)
    print('Tiny learning:',report['status'],flush=True)
    if report['status']!='passed':raise SystemExit(1)
