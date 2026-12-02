"""Verify evidence and fingerprints without starting formal training."""
import json
from pathlib import Path
from tomato_cv.io import save_json,file_sha256

ROOT=Path(__file__).resolve().parents[1]


if __name__=='__main__':
    checks={}
    foundation=json.loads((ROOT/'artifacts/checks/stage_0_1_readiness.json').read_text())
    checks['foundation']={'status':'passed' if foundation.get('stage_0_1_passed') else 'failed'}
    for name,file in [('model_shapes_and_gradients','model_checks.json'),('tiny_learning','tiny_learning.json'),
                      ('checkpoint_recovery','checkpoint_recovery.json'),('real_data_recovery','data_checkpoint_recovery.json')]:
        path=ROOT/'artifacts/checks'/file
        if not path.exists():
            checks[name]={'status':'pending'};continue
        report=json.loads(path.read_text())
        verified=report.get('verified_files',{})
        fresh=bool(verified) and all((ROOT/relative).exists() and file_sha256(ROOT/relative)==digest for relative,digest in verified.items())
        status='passed' if report['status']=='passed' and fresh else ('stale' if not fresh else 'failed')
        checks[name]={'status':status,'path':str(path.relative_to(ROOT)),'evidence_sha256':file_sha256(path)}
    if checks['model_shapes_and_gradients']['status']=='passed':
        report=json.loads((ROOT/'artifacts/checks/model_checks.json').read_text())
        if set(report['classification'])!={'shallow','deep','residual','resnet18','regnet_y_400mf'} or set(report['super_resolution'])!={'A2','B2','A3','B3'} or not report['reference_pretrained_weights_verified']:
            checks['model_shapes_and_gradients']['status']='failed'
    ready=all(value['status']=='passed' for value in checks.values())
    result={'status':'passed' if ready else 'not_ready','model_pilots_passed':ready,
        'full_training_allowed':False,'formal_training_started':False,'checks':checks,
        'colab_cuda':'Not checked on this Mac; run the same diagnostics on the actual CUDA allocation before using it.',
        'next_stage':'Formal training/evaluation runners, validation-based checkpoint selection and experiment scheduling.',
        'resume_support':'Fresh-process CPU/MPS replay verified with stochastic single-worker data. Worker prefetch is explicitly rejected.'}
    save_json(ROOT/'artifacts/checks/stage_02_readiness.json',result)
    print(json.dumps(result,indent=2))
    if not ready:raise SystemExit(2)
