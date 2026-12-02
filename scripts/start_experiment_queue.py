"""Launch a durable serial queue in its own session; keep the Mac awake while it runs."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
import zipfile
from tomato_cv.io import save_json,file_sha256
from tomato_cv.run_config import require_model_gates

ROOT=Path(__file__).resolve().parents[1]


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--device',choices=['cpu','mps','cuda'],default='mps')
    location=parser.add_mutually_exclusive_group()
    location.add_argument('--queue-dir',type=Path);location.add_argument('--resume-queue',type=Path);args=parser.parse_args()
    require_model_gates(ROOT,args.device,smoke=False)
    if args.resume_queue:
        queue=args.resume_queue.resolve()
        if not queue.is_relative_to(ROOT):raise ValueError('Queue outside project')
        plan=json.loads((queue/'queue_plan.json').read_text())
        if plan['device']!=args.device:raise ValueError('Queue backend differs')
        state_path=queue/'queue_state.json'
        if state_path.exists():
            state=json.loads(state_path.read_text())
            if state['status']=='running':
                try:os.kill(state['coordinator_pid'],0)
                except ProcessLookupError:pass
                else:raise RuntimeError('Queue coordinator is already running')
    else:
        queue=(args.queue_dir or ROOT/f'artifacts/runs/primary_{args.device}_{time.strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:6]}').resolve()
        if not queue.is_relative_to(ROOT):raise ValueError('Queue outside project')
        queue.mkdir(parents=True,exist_ok=False)
        runs=[]
        for name in ['C01','C02','C03','C04','C05','C06','B01','B02','S-A2','S-B2','S-A3','S-B3']:
            path=ROOT/f'configs/experiments/{name}.json';config=json.loads(path.read_text())
            runs.append({'run_id':name,'config':str(path.relative_to(ROOT)),'config_sha256':file_sha256(path),
                'budget':{'epochs':config['epochs']} if config['task']=='classification' else {'optimizer_updates':config['max_steps']}})
        archive=queue/'code_snapshot.zip'
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as zip:
            for folder in ['src','scripts','configs','tests']:
                for path in sorted((ROOT/folder).rglob('*')):
                    if path.is_file() and path.suffix in {'.py','.json'}:zip.write(path,path.relative_to(ROOT))
            for name in ['pyproject.toml','requirements-lock-macos.txt','README.md']:zip.write(ROOT/name,name)
        contract_files=['artifacts/manifests/leaf_splits.csv','artifacts/manifests/class_to_index.json',
            'artifacts/manifests/train_normalization.json','artifacts/manifests/sr_pairs.csv','configs/leaf_scope.json']
        # PNG loading is supported; include a cache fingerprint only when a cache exists.
        if (ROOT/'data/cache/sr_rgb/manifest.json').is_file():
            contract_files.append('data/cache/sr_rgb/manifest.json')
        save_json(queue/'queue_plan.json',{'schema_version':1,'created_at_utc':datetime.now(timezone.utc).isoformat(),
            'device':args.device,'runs':runs,'selection':'validation_only','source_archive_sha256':file_sha256(archive),
            'data_contract':{relative:file_sha256(ROOT/relative) for relative in contract_files},
            'keep_awake':'caffeinate -i on macOS; no changes to global sleep settings'})
    command=[sys.executable,'-u','scripts/run_experiment_queue.py','--queue',str(queue)]
    if sys.platform=='darwin':command=['/usr/bin/caffeinate','-i',*command]
    with (queue/'coordinator.log').open('a') as stream:
        process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    save_json(queue/'launcher.json',{'pid':process.pid,'queue':str(queue.relative_to(ROOT)),'command':command})
    save_json(ROOT/'artifacts/checks/active_experiment_queue.json',{'queue':str(queue.relative_to(ROOT)),
        'backend':args.device,'launcher_pid':process.pid,'started_at_utc':datetime.now(timezone.utc).isoformat()})
    print(queue)
    print('Launcher PID',process.pid)
