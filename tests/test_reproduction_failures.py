"""Fresh-clone reproduction paths without network access or training jobs."""
import io
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('dataset,expected_sources', [('div2k', 6), ('benchmarks', 76)])
def test_standalone_acquisition_creates_metadata(tmp_path, monkeypatch, dataset, expected_sources):
    script = tmp_path / 'scripts/acquire_data.py'
    script.parent.mkdir()
    script.write_bytes((ROOT / 'scripts/acquire_data.py').read_bytes())
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, 'w'):
        pass

    def response(*args, **kwargs):
        stream = io.BytesIO(archive.getvalue())
        stream.headers = {'Content-Length': str(len(archive.getvalue()))}
        return stream

    monkeypatch.setattr('urllib.request.urlopen', response)
    monkeypatch.setattr('sys.argv', ['acquire_data.py', '--dataset', dataset])
    runpy.run_path(str(script), run_name='__main__')
    provenance = json.loads((tmp_path / f'data/metadata/{dataset}_provenance.json').read_text())
    assert len(provenance['sources']) == expected_sources


def queue_fixture(root):
    script = root / 'scripts/start_experiment_queue.py'
    script.parent.mkdir(parents=True)
    script.write_bytes((ROOT / 'scripts/start_experiment_queue.py').read_bytes())
    for name in ['pyproject.toml', 'requirements-lock-macos.txt', 'README.md']:
        (root / name).write_text('fixture\n')
    for name in ['C01', 'C02', 'C03', 'C04', 'C05', 'C06', 'B01', 'B02', 'S-A2', 'S-B2', 'S-A3', 'S-B3']:
        path = root / f'configs/experiments/{name}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'task': 'super_resolution', 'max_steps': 1} if name.startswith('S-') else {'task': 'classification', 'epochs': 1}))
    for relative in ['artifacts/manifests/leaf_splits.csv', 'artifacts/manifests/class_to_index.json',
                     'artifacts/manifests/train_normalization.json', 'artifacts/manifests/sr_pairs.csv',
                     'configs/leaf_scope.json']:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('fixture\n')
    return script


@pytest.mark.parametrize('with_cache', [False, True])
def test_queue_launch_accepts_optional_cache(tmp_path, monkeypatch, with_cache):
    script = queue_fixture(tmp_path)
    cache = tmp_path / 'data/cache/sr_rgb/manifest.json'
    if with_cache:
        cache.parent.mkdir(parents=True)
        cache.write_text('{}')
    launched = []
    monkeypatch.setattr('tomato_cv.run_config.require_model_gates', lambda *args, **kwargs: None)
    monkeypatch.setattr('subprocess.Popen', lambda command, **kwargs: launched.append(command) or SimpleNamespace(pid=12345))
    queue = tmp_path / 'artifacts/runs/fresh'
    monkeypatch.setattr('sys.argv', ['start', '--device', 'cpu', '--queue-dir', str(queue)])
    runpy.run_path(str(script), run_name='__main__')
    plan = json.loads((queue / 'queue_plan.json').read_text())
    assert ('data/cache/sr_rgb/manifest.json' in plan['data_contract']) is with_cache
    assert len(plan['runs']) == 12
    assert len(launched) == 1


def test_resume_outside_project_is_rejected_before_writes(tmp_path, monkeypatch):
    project = tmp_path / 'project'
    script = queue_fixture(project)
    outside = tmp_path / 'outside'
    outside.mkdir()
    plan = outside / 'queue_plan.json'
    plan.write_text(json.dumps({'device': 'cpu'}))
    before = plan.read_bytes()
    launched = []
    monkeypatch.setattr('tomato_cv.run_config.require_model_gates', lambda *args, **kwargs: None)
    monkeypatch.setattr('subprocess.Popen', lambda command, **kwargs: launched.append(command) or SimpleNamespace(pid=12345))
    monkeypatch.setattr('sys.argv', ['start', '--device', 'cpu', '--resume-queue', str(outside)])
    with pytest.raises(ValueError, match='Queue outside project'):
        runpy.run_path(str(script), run_name='__main__')
    assert list(outside.iterdir()) == [plan]
    assert plan.read_bytes() == before
    assert not launched
