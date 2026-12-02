"""Time real full-size DIV2K validation; discard smoke-model quality scores."""
from pathlib import Path
import json
import time
import torch
from tomato_cv.release import load_evaluation_checkpoint
from tomato_cv.validation import evaluate_sr
from tomato_cv.io import save_json

ROOT=Path(__file__).resolve().parents[1]


if __name__=='__main__':
    if not torch.backends.mps.is_available():raise RuntimeError('Metal unavailable')
    torch.set_num_threads(4)
    verification=json.loads((ROOT/'artifacts/checks/formal_runner_verification.json').read_text())
    directory=ROOT/verification['directory'];report={'purpose':'full-size validation timing only; no quality result or benchmark selection','device':'mps','runs':[]}
    for name in ['S-A2','S-B3']:
        model,cfg,_=load_evaluation_checkpoint(ROOT,directory/f'{name}_mps/best.pt','mps')
        cfg=dict(cfg,mode='formal')
        torch.mps.synchronize();start=time.perf_counter()
        _,records=evaluate_sr(model,ROOT,cfg,'mps',dataset='DIV2K')
        torch.mps.synchronize();seconds=time.perf_counter()-start
        row={'run_id':name,'validation_images':len(records),'seconds':seconds,'estimated_twenty_validations_hours':seconds*20/3600}
        report['runs'].append(row);save_json(ROOT/'artifacts/checks/full_validation_throughput.json',report)
        print(row,flush=True);del model;torch.mps.empty_cache()
    report['status']='completed';save_json(ROOT/'artifacts/checks/full_validation_throughput.json',report)
