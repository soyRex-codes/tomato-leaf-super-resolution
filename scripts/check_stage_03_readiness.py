"""Gate formal execution on current runner smoke evidence and passing tests."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from tomato_cv.io import save_json,file_sha256
from tomato_cv.provenance import fingerprints

ROOT=Path(__file__).resolve().parents[1]


if __name__=='__main__':
    evidence_path=ROOT/'artifacts/checks/formal_runner_verification.json'
    evidence=json.loads(evidence_path.read_text())
    files=evidence['verified_files']
    fresh=all(file_sha256(ROOT/path)==digest for path,digest in files.items())
    expected={'C01','C02','C03','C04','C05','C06','B01','B02','S-A2','S-B2','S-A3','S-B3'}
    matrix={r['run_id'] for r in evidence['matrix']}
    suites=list(ET.parse(ROOT/'artifacts/checks/tests.xml').getroot().iter('testsuite'))
    counts={key:sum(int(s.get(key,0)) for s in suites) for key in ['tests','failures','errors','skipped']}
    latest=max(p.stat().st_mtime for folder in ['src','tests'] for p in (ROOT/folder).rglob('*.py'))
    tests_passed=counts['tests']>0 and not any(counts[k] for k in ['failures','errors','skipped']) and (ROOT/'artifacts/checks/tests.xml').stat().st_mtime>=latest
    phase2=json.loads((ROOT/'artifacts/checks/stage_02_readiness.json').read_text())
    verified=evidence['status']=='passed' and fresh and matrix==expected and tests_passed and phase2['model_pilots_passed']
    verified=verified and len(evidence['resume_cases'])>=3 and all(r['status']=='passed' for r in evidence['resume_cases']) and len(evidence['evaluation_checks'])==2
    paths=list(files)+['scripts/check_stage_03_readiness.py']+[str(p.relative_to(ROOT)) for p in (ROOT/'tests').glob('*.py')]
    paths += [str(p.relative_to(ROOT)) for p in (ROOT/'configs/experiments').glob('*.json')]
    report={'status':'passed' if verified else 'not_ready','formal_runners_verified':verified,
        'formal_training_started':False,'tests':counts,'matrix_run_count':len(evidence['matrix']),
        'fresh_process_resume_cases':len(evidence['resume_cases']),'validation_only_selection':True,
        'final_scoring_requires_frozen_release':True,'verified_files':fingerprints(ROOT,paths),
        'verification_evidence_sha256':file_sha256(evidence_path),
        'tested_training_backends':sorted({x['device'] for x in evidence['resume_cases']}),
        'limits':['Smoke validation uses small held-out subsets/crops, not final project scores.',
            'CUDA must pass model and runner diagnostics on the allocated runtime before use.',
            'Exact mid-epoch replay supports num_workers=0.']}
    save_json(ROOT/'artifacts/checks/stage_03_readiness.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='verified_files'},indent=2))
    if not verified:raise SystemExit(2)
