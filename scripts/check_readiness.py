"""Check stage 0/1 evidence; never authorize full training before model/pilot gates."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from tomato_cv.io import file_sha256, save_json

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    checks = {}
    for name, relative in [('environment', 'artifacts/checks/environment.json'),
                           ('leaf_splits', 'artifacts/checks/leaf_split_audit.json'),
                           ('super_resolution_data', 'artifacts/checks/sr_data_audit.json'),
                           ('train_only_statistics', 'artifacts/manifests/train_normalization.json'),
                           ('dataloaders', 'artifacts/checks/dataloaders.json')]:
        path = ROOT / relative
        if not path.exists():
            checks[name] = {'status': 'pending', 'path': relative}
        else:
            report = json.loads(path.read_text())
            checks[name] = {'status': report['status'], 'path': relative, 'report_sha256': file_sha256(path)}
    test_path = ROOT / 'artifacts/checks/tests.xml'
    if test_path.exists():
        suites = list(ET.parse(test_path).getroot().iter('testsuite'))
        counts = {key: sum(int(suite.get(key, 0)) for suite in suites) for key in ['tests', 'failures', 'errors', 'skipped']}
        checks['tests'] = {'status': 'passed' if counts['tests'] > 0 and not (counts['errors'] or counts['failures'] or counts['skipped']) else 'failed', **counts}
        latest_source = max(path.stat().st_mtime for folder in ['src', 'tests'] for path in (ROOT / folder).rglob('*.py'))
        if test_path.stat().st_mtime < latest_source:
            checks['tests']['status'] = 'stale'
    else:
        checks['tests'] = {'status': 'pending'}
    lock_path = ROOT / 'artifacts/manifests/leaf_split_lock.json'
    if lock_path.exists():
        lock = json.loads(lock_path.read_text())
        expected = [('manifest_sha256', 'artifacts/manifests/leaf_splits.csv'),
                    ('class_mapping_sha256', 'artifacts/manifests/class_to_index.json'),
                    ('scope_sha256', 'configs/leaf_scope.json')]
        matches = all((ROOT / relative).exists() and file_sha256(ROOT / relative) == lock[key] for key, relative in expected)
        norm = ROOT / 'artifacts/manifests/train_normalization.json'
        if norm.exists():
            matches &= json.loads(norm.read_text())['manifest_sha256'] == lock['manifest_sha256']
        checks['split_lock'] = {'status': 'passed' if matches else 'failed'}
    else:
        checks['split_lock'] = {'status': 'pending'}
    baseline_path = ROOT / 'artifacts/checks/interpolation_per_image.csv'
    if baseline_path.exists():
        with baseline_path.open() as stream:
            rows = list(csv.DictReader(stream))
        expected = {(ds, str(scale), f'{image:03d}', method) for ds, count in [('Set5', 5), ('Set14', 14)] for scale in [2, 3] for image in range(1, count+1) for method in ['bilinear', 'bicubic']}
        observed = {(r['dataset'], r['scale'], r['image_id'], r['method']) for r in rows}
        checks['interpolation_baselines'] = {'status': 'passed' if len(rows) == len(expected) and observed == expected else 'failed', 'records': len(rows)}
    else:
        checks['interpolation_baselines'] = {'status': 'pending'}
    sr_report = ROOT / 'artifacts/checks/sr_data_audit.json'
    sr_manifest = ROOT / 'artifacts/manifests/sr_pairs.csv'
    if sr_report.exists() and sr_manifest.exists():
        matches = json.loads(sr_report.read_text()).get('manifest_sha256') == file_sha256(sr_manifest)
        checks['sr_manifest_lock'] = {'status': 'passed' if matches else 'failed'}
    ready = all(value['status'] == 'passed' for value in checks.values())
    report = {'status': 'passed' if ready else 'not_ready', 'stage_0_1_passed': ready,
        'full_training_allowed': False, 'checks': checks,
        'remaining_before_full_training': ['Implement and verify actual model dimensions', 'Tiny-set overfit and checkpoint-resume pilot', 'Verify the chosen Colab CUDA runtime if used'],
        'implementation_sha256': {str(path.relative_to(ROOT)): file_sha256(path) for folder in ['src', 'scripts', 'tests', 'configs'] for path in sorted((ROOT / folder).rglob('*')) if path.suffix in ['.py', '.json']},
        'formal_training_started': False,
        'diagnostic_training_evidence': 'artifacts/checks/stage_02_readiness.json'}
    save_json(ROOT / 'artifacts/checks/stage_0_1_readiness.json', report)
    print(json.dumps(report, indent=2))
    return 0 if ready else 2


if __name__ == '__main__':
    raise SystemExit(main())
