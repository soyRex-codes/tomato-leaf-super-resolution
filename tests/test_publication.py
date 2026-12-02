"""Repository safety policy is tested without real credentials or model files."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('publication', Path(__file__).resolve().parents[1] / 'tools/check_publication.py')
publication = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publication)


def write(root, relative, content=b'example'):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return relative


def test_source_and_curated_summaries_are_allowed(tmp_path):
    names = [write(tmp_path, 'src/model.py'), write(tmp_path, 'results/summary/scores.csv')]
    assert publication.violations(tmp_path, names) == []


def test_environment_and_model_files_are_rejected(tmp_path):
    names = [write(tmp_path, '.env'), write(tmp_path, 'model.pt'), write(tmp_path, 'artifacts/log.json')]
    assert len(publication.violations(tmp_path, names)) == 3


def test_environment_example_is_allowed(tmp_path):
    assert publication.violations(tmp_path, [write(tmp_path, '.env.example')]) == []


def test_large_file_is_rejected(tmp_path):
    name = write(tmp_path, 'assets/large.bin')
    with (tmp_path / name).open('r+b') as stream:
        stream.truncate(publication.MAX_FILE_BYTES + 1)
    assert any('5 MiB' in error for error in publication.violations(tmp_path, [name]))


def test_non_summary_results_are_rejected(tmp_path):
    name = write(tmp_path, 'results/raw_predictions.csv')
    assert publication.violations(tmp_path, [name])


def test_symlink_cannot_bypass_policy(tmp_path):
    write(tmp_path, 'target.txt')
    (tmp_path / 'link.txt').symlink_to(tmp_path / 'target.txt')
    assert publication.violations(tmp_path, ['link.txt'])
