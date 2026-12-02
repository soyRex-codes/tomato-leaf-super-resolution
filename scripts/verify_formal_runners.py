"""End-to-end smoke matrix and interrupted-run equivalence. Never full training."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid
import torch
from check_recovery import state_difference
from tomato_cv.io import save_json,file_sha256
from tomato_cv.provenance import fingerprints

ROOT=Path(__file__).resolve().parents[1]
SOURCES=['src/tomato_cv/run_config.py','src/tomato_cv/run_state.py','src/tomato_cv/training.py',
    'src/tomato_cv/cached_sr.py',
    'src/tomato_cv/validation.py','src/tomato_cv/release.py','src/tomato_cv/cli.py',
    'scripts/train_classifier.py','scripts/train_sr.py','scripts/evaluate_classifier.py','scripts/evaluate_sr.py',
    'scripts/freeze_release.py','scripts/verify_formal_runners.py','scripts/check_recovery.py']


def execute(args:list[str],log:Path,*,expect_failure:bool=False):
    with log.open('w') as stream:
        completed=subprocess.run([sys.executable,*args],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    if (completed.returncode!=0)!=expect_failure:raise RuntimeError(f'Unexpected exit {completed.returncode}; see {log}')


def train(run_id,device,path,log,*,stop=None,resume=False):
    task='sr' if run_id.startswith('S-') else 'classifier'
    args=[f'scripts/train_{task}.py','--config',f'configs/experiments/{run_id}.json','--device',device,'--smoke','--run-dir',str(path)]
    if stop is not None:args+=['--stop-after-steps',str(stop)]
    if resume:args+=['--resume',str(path/'last.pt')]
    execute(args,log)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--device',choices=['cpu','mps','cuda'],default='cpu');args=parser.parse_args()
    torch.set_num_threads(2)
    directory=ROOT/'artifacts/smoke_runs'/f'verification_{time.strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:6]}'
    directory.mkdir(parents=True)
    start_hashes=fingerprints(ROOT,SOURCES)
    report={'status':'passed','smoke_only':True,'formal_training_started':False,
        'directory':str(directory.relative_to(ROOT)),'matrix':[],'resume_cases':[],'evaluation_checks':[]}
    for run_id in ['C01','C02','C03','C04','C05','C06','B01','B02','S-A2','S-B2','S-A3','S-B3']:
        path=directory/f'{run_id}_{args.device}'
        train(run_id,args.device,path,directory/f'{run_id}.log')
        summary=json.loads((path/'summary.json').read_text());config=json.loads((path/'config.json').read_text())
        assert summary['status']=='completed' and summary['mode']=='smoke'
        assert summary['best'] is not None and summary['test_or_benchmark_used_for_selection'] is False
        # Independently recompute the selected row from the validation journal.
        with (path/'validation.csv').open() as stream:rows=list(csv.DictReader(stream))
        if config['task']=='classification':
            selected=max(rows,key=lambda x:(float(x['val_accuracy']),-float(x['val_loss']),-int(x['global_step'])))
        else:selected=max(rows,key=lambda x:(float(x['val_psnr_db']),float(x['val_ssim']),-int(x['global_step'])))
        assert int(selected['global_step'])==summary['best']['global_step']
        report['matrix'].append({'run_id':run_id,'device':args.device,'global_step':summary['global_step'],
            'status':'passed','independent_selection_match':True})
        print('SMOKE',run_id,'passed',flush=True)
    for device in list(dict.fromkeys(['cpu',args.device])):
        for run_id,stop in [('C02',1),('B01',4),('S-B3',1)]:
            baseline=directory/f'{run_id}_{device}'
            if not baseline.exists():train(run_id,device,baseline,directory/f'{run_id}_{device}_continuous.log')
            resumed=directory/f'{run_id}_{device}_resumed'
            train(run_id,device,resumed,directory/f'{run_id}_{device}_interrupt.log',stop=stop)
            # Reproduce an extra log row written after the last durable checkpoint.
            with (resumed/'steps.csv').open(newline='') as stream:
                reader=csv.DictReader(stream);fields=reader.fieldnames;row=next(reader)
            with (resumed/'steps.csv').open('a',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=fields);writer.writerow(row|{'global_step':999999})
            train(run_id,device,resumed,directory/f'{run_id}_{device}_resume.log',resume=True)
            a=torch.load(baseline/'last.pt',map_location='cpu',weights_only=True)
            b=torch.load(resumed/'last.pt',map_location='cpu',weights_only=True)
            errors={key:state_difference(a[key],b[key]) for key in ['model','optimizer','scheduler']}
            assert a['progress']==b['progress'] and a['data_state']==b['data_state']
            tolerance=0 if device=='cpu' else .00001
            assert max(errors.values())<=tolerance
            for name in ['steps','epochs','validation']:
                assert (baseline/f'{name}.csv').read_text()==(resumed/f'{name}.csv').read_text()
            report['resume_cases'].append({'run_id':run_id,'device':device,'status':'passed',
                'state_max_errors':errors,'journals_identical':True,'uncheckpointed_row_removed':True})
            print('RESUME',device,run_id,'passed',flush=True)
    for run_id in ['C01','S-B3']:
        run=directory/f'{run_id}_{args.device}';task='classifier' if run_id=='C01' else 'sr'
        output=directory/f'{run_id}_evaluation'
        command=[f'scripts/evaluate_{task}.py','--checkpoint',str(run/'best.pt'),'--device',args.device,'--output',str(output)]
        if task=='sr':command+=['--save-images']
        execute(command,directory/f'{run_id}_evaluation.log')
        document=json.loads((output/'metrics.json').read_text());selection=json.loads((run/'summary.json').read_text())['best']
        key='loss' if task=='classifier' else 'psnr_db';selected_key='val_loss' if task=='classifier' else 'val_psnr_db'
        assert abs(float(document['metrics'][key])-float(selection[selected_key]))<1e-6
        guard=command[:]
        guard+=['--split','test'] if task=='classifier' else ['--dataset','Set5']
        execute(guard,directory/f'{run_id}_final_scoring_rejected.log',expect_failure=True)
        report['evaluation_checks'].append({'run_id':run_id,'status':'passed','selected_metrics_reproduced':True,'smoke_final_scoring_rejected':True})
    if fingerprints(ROOT,SOURCES)!=start_hashes:raise RuntimeError('Runner source changed during verification')
    report['verified_files']=start_hashes
    save_json(ROOT/'artifacts/checks/formal_runner_verification.json',report)
    print('All runner smoke checks passed.',flush=True)
