"""Execute the immutable, validation-selected release without tuning on final data."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from tomato_cv.io import file_sha256, save_json, write_csv
from tomato_cv.evaluation import rgb_to_y, resize_plane, evaluate_y
from tomato_cv.sr_data import load_rgb, aligned_hr

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'mps', 'cuda'], required=True)
    args = parser.parse_args()
    release = args.release.resolve()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT):
        raise ValueError('Evaluation directory must be inside the project')
    document = json.loads(release.read_text())
    assert document['selection_basis'] == 'validation_only'
    jobs = []
    for model in document['models']:
        checkpoint = ROOT/model['checkpoint']
        assert file_sha256(checkpoint) == model['checkpoint_sha256']
        partitions = ['test'] if model['task'] == 'classification' else ['Set5', 'Set14']
        for partition in partitions:
            jobs.append({'run_id': model['run_id'], 'task': model['task'],
                'partition': partition, 'checkpoint': model['checkpoint'],
                'checkpoint_sha256': model['checkpoint_sha256']})
    assert len(jobs) == 9
    records = list(csv.DictReader((ROOT/'artifacts/manifests/sr_pairs.csv').open()))
    qualitative = {dataset: sorted({r['image_id'] for r in records if r['dataset']==dataset
                  and r['split']==('valid' if dataset=='DIV2K' else 'benchmark')})[:count]
                  for dataset,count in [('DIV2K',3),('Set5',2),('Set14',2)]}
    plan = {'schema_version':1, 'release': str(release.relative_to(ROOT)),
        'release_sha256':file_sha256(release), 'device':args.device, 'jobs':jobs,
        'qualitative_image_ids':qualitative, 'policy':'No retraining, reselection, or metric changes after final scoring.'}
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out/'evaluation_plan.json'
    if plan_path.exists():
        assert json.loads(plan_path.read_text()) == plan
    else:
        with plan_path.open('x') as stream:
            json.dump(plan,stream,indent=2)
    leaves = [r for r in csv.DictReader((ROOT/'artifacts/manifests/leaf_splits.csv').open()) if r['split']=='test']
    assert len(leaves)==2286
    files = {r['path']:r['file_sha256'] for r in leaves}
    benchmark = [r for r in records if r['split']=='benchmark']
    assert len(benchmark)==38
    for row in benchmark:
        for prefix in ['lr','hr']:
            files[row[prefix+'_path']] = row[prefix+'_sha256']
    for relative,digest in files.items():
        assert file_sha256(ROOT/relative)==digest, relative
    baselines = list(csv.DictReader((ROOT/'artifacts/checks/interpolation_per_image.csv').open()))
    lookup = {(r['dataset'],r['image_id'],int(r['scale']),r['method']):r for r in baselines}
    reproduced=[]
    for row in benchmark:
        scale=int(row['scale'])
        low=load_rgb(ROOT/row['lr_path'])
        high=aligned_hr(load_rgb(ROOT/row['hr_path']),low,scale)
        target=rgb_to_y(high)
        for method in ['bilinear','bicubic']:
            scores=evaluate_y(target,resize_plane(rgb_to_y(low),target.shape,method),scale)
            old=lookup[(row['dataset'],row['image_id'],scale,method)]
            for key in ['psnr_db','ssim']:
                assert abs(scores[key]-float(old[key]))<1e-9, (row,method,key)
            reproduced.append({'dataset':row['dataset'],'image_id':row['image_id'],
                'scale':scale,'method':method,**scores})
    assert len(reproduced)==76
    write_csv(out/'interpolation_recomputed.csv',reproduced)
    save_json(out/'input_integrity.json',{'status':'passed','test_images':len(leaves),
        'benchmark_pairs':len(benchmark),'verified_unique_raw_files':len(files),
        'recomputed_baseline_rows':len(reproduced),'baseline_tolerance':1e-9,
        'release_sha256':file_sha256(release),'checked_at_utc':datetime.now(timezone.utc).isoformat()})
    for job in jobs:
        name=f"{job['run_id']}_{job['partition']}"
        destination=out/name
        metric_file=destination/'metrics.json'
        if metric_file.exists():
            done=json.loads(metric_file.read_text())
            assert done['checkpoint_sha256']==job['checkpoint_sha256'] and done['partition']==job['partition']
            print('Already complete:',name,flush=True)
            continue
        script='evaluate_classifier.py' if job['task']=='classification' else 'evaluate_sr.py'
        command=[sys.executable,str(ROOT/'scripts'/script),'--checkpoint',str(ROOT/job['checkpoint']),
                 '--release',str(release),'--device',args.device,'--output',str(destination)]
        command += ['--split','test'] if job['task']=='classification' else ['--dataset',job['partition'],'--save-images']
        print(datetime.now(timezone.utc).isoformat(),'Evaluating',name,flush=True)
        with (out/f'{name}.log').open('a') as log:
            result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{name} failed; see {out/name}.log')
        print(name,json.loads(metric_file.read_text())['metrics'],flush=True)
    save_json(out/'evaluation_completed.json',{'status':'completed','jobs':len(jobs),
        'release_sha256':file_sha256(release),'completed_at_utc':datetime.now(timezone.utc).isoformat(),
        'results':[{**job,'metrics':json.loads((out/f"{job['run_id']}_{job['partition']}"/'metrics.json').read_text())['metrics']} for job in jobs]})
    print('All nine final evaluations completed.',flush=True)


if __name__=='__main__':
    main()
