"""Persistent, serial full-budget experiment queue; no final test/benchmark scoring."""
from __future__ import annotations
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time
from datetime import datetime,timezone
from tomato_cv.io import save_json,file_sha256
from tomato_cv.run_config import require_model_gates

ROOT=Path(__file__).resolve().parents[1]


def now():return datetime.now(timezone.utc).isoformat()


def progress(path):
    result={'global_step':0,'completed_epochs':0}
    for name,key,column in [('steps','global_step','global_step'),('epochs','completed_epochs','epoch')]:
        file=path/f'{name}.csv'
        if not file.exists():continue
        try:
            with file.open() as stream:rows=list(csv.DictReader(stream))
            complete=[r for r in rows if r.get(column) is not None and str(r[column]).isdigit()]
            if complete:result[key]=int(complete[-1][column])+(1 if key=='completed_epochs' else 0)
        except (OSError,ValueError,csv.Error):pass
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--queue',type=Path,required=True)
    parser.add_argument('--stop',action='store_true');args=parser.parse_args();queue=args.queue.resolve()
    if not queue.is_relative_to(ROOT):raise ValueError('Queue outside project')
    if args.stop:
        (queue/'STOP_REQUESTED').touch();print('Requested stop; last durable checkpoint will be retained.');return
    plan=json.loads((queue/'queue_plan.json').read_text());device=plan['device']
    require_model_gates(ROOT,device,smoke=False)
    lock=(queue/'.queue.lock').open('a')
    try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('This queue already has an active coordinator')
    (queue/'STOP_REQUESTED').unlink(missing_ok=True)
    status={'status':'running','coordinator_pid':os.getpid(),'device':device,'started_at_utc':now(),'updated_at_utc':now(),'runs':[],
        'policy':'serial full-budget training; validation-only selection; no final test scoring'}
    save_json(queue/'queue_state.json',status)
    for entry in plan['runs']:
        for relative,digest in plan.get('data_contract',{}).items():
            if file_sha256(ROOT/relative)!=digest:raise RuntimeError(f'Queue data contract changed: {relative}')
        if shutil.disk_usage(ROOT).free<10*1024**3:raise RuntimeError('Less than 10 GiB free; queue stopped before launching another run')
        if file_sha256(ROOT/entry['config'])!=entry['config_sha256']:raise RuntimeError('Queue config changed')
        require_model_gates(ROOT,device,smoke=False)
        run=queue/entry['run_id'];summary=run/'summary.json'
        if summary.exists() and json.loads(summary.read_text())['status']=='completed':
            if json.loads(summary.read_text())['mode']!='formal':raise RuntimeError('A completed smoke run cannot satisfy the queue')
            status['runs'].append({'run_id':entry['run_id'],'status':'completed','path':str(run.relative_to(ROOT))});continue
        task='sr' if entry['run_id'].startswith('S-') else 'classifier'
        command=[sys.executable,'-u',f'scripts/train_{task}.py','--config',entry['config'],'--device',device,'--run-dir',str(run)]
        if run.exists():
            if not (run/'last.pt').exists():raise RuntimeError(f'Incomplete run has no checkpoint: {run}')
            command+=['--resume',str(run/'last.pt')]
        active={'run_id':entry['run_id'],'status':'running','path':str(run.relative_to(ROOT)),'started_at_utc':now()}
        status['runs'].append(active);status['current_run']=entry['run_id']
        print(now(),'Starting',entry['run_id'],flush=True)
        with (queue/f'{entry["run_id"]}.log').open('a') as output:
            process=subprocess.Popen(command,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT)
            active['pid']=process.pid
            while process.poll() is None:
                active.update(progress(run));status['updated_at_utc']=now();save_json(queue/'queue_state.json',status)
                if (queue/'STOP_REQUESTED').exists():
                    process.terminate()
                    try:process.wait(timeout=30)
                    except subprocess.TimeoutExpired:process.kill();process.wait()
                    active['status']='stopped_at_last_checkpoint';status['status']='stopped';save_json(queue/'queue_state.json',status);return
                time.sleep(5)
        if process.returncode!=0:
            active['status']='failed';active['exit_code']=process.returncode;status['status']='failed'
            save_json(queue/'queue_state.json',status);raise RuntimeError(f'Run {entry["run_id"]} failed; inspect its log')
        completed=json.loads(summary.read_text())
        if completed['status']!='completed' or completed['mode']!='formal':raise RuntimeError('Queue child did not finish a formal budget')
        active.update(status='completed',finished_at_utc=now(),best=completed['best'])
        status['updated_at_utc']=now();save_json(queue/'queue_state.json',status)
        with (queue/f'{entry["run_id"]}_plot.log').open('w') as output:
            subprocess.run([sys.executable,'scripts/plot_run.py','--run',str(run)],cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,check=True)
    status['status']='completed';status['current_run']=None;status['updated_at_utc']=now();save_json(queue/'queue_state.json',status)


if __name__=='__main__':
    try:main()
    except Exception as error:
        if '--queue' in sys.argv:
            path=Path(sys.argv[sys.argv.index('--queue')+1])/'queue_state.json'
            if path.exists():
                state=json.loads(path.read_text())
                if state.get('coordinator_pid')==os.getpid():
                    state.update(status='failed',error=str(error),updated_at_utc=now());save_json(path,state)
        raise
