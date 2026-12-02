"""Failure injection for recovery; a failed recovery must not lose durable rows."""
import csv

import pytest

from tomato_cv.run_state import Journal, publish_best


def log(path, name, rows=3):
    file = path / f'{name}.csv'
    with file.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['step', 'loss'])
        writer.writeheader()
        for step in range(rows):
            writer.writerow({'step': step, 'loss': 0.1})
    return file


def test_failed_recovery_write_keeps_original_journal(tmp_path, monkeypatch):
    file = log(tmp_path, 'steps')
    before = file.read_bytes()

    def interrupted_write(writer, rows):
        writer.writerow(list(rows)[0])
        raise OSError('simulated disk failure during recovery')

    monkeypatch.setattr(csv.DictWriter, 'writerows', interrupted_write)
    with pytest.raises(OSError, match='simulated disk failure'):
        Journal(tmp_path, {'steps': ['step', 'loss']}, {'steps': 2})
    assert file.read_bytes() == before
    assert not list(tmp_path.glob('*.part'))


def test_all_logs_are_validated_before_any_are_trimmed(tmp_path):
    first = log(tmp_path, 'steps')
    second = log(tmp_path, 'epochs', rows=1)
    before = {path: path.read_bytes() for path in [first, second]}
    with pytest.raises(RuntimeError, match='missing durable log rows'):
        Journal(tmp_path, {'steps': ['step', 'loss'], 'epochs': ['step', 'loss']}, {'steps': 2, 'epochs': 2})
    assert all(path.read_bytes() == data for path, data in before.items())


@pytest.mark.parametrize('count', [-1, True, 1.5])
def test_invalid_resume_count_is_rejected_without_mutation(tmp_path, count):
    file = log(tmp_path, 'steps')
    before = file.read_bytes()
    with pytest.raises(ValueError, match='journal row count'):
        Journal(tmp_path, {'steps': ['step', 'loss']}, {'steps': count})
    assert file.read_bytes() == before


def test_failed_best_checkpoint_copy_cleans_temporary_file(tmp_path, monkeypatch):
    (tmp_path / 'selected.pt').write_bytes(b'selected')
    best = tmp_path / 'best.pt'
    best.write_bytes(b'previous')
    def copy_failure(*args):
        raise OSError('disk failure')

    monkeypatch.setattr('tomato_cv.run_state.shutil.copyfileobj', copy_failure)
    with pytest.raises(OSError, match='disk failure'):
        publish_best(tmp_path, 'selected.pt')
    assert best.read_bytes() == b'previous'
    assert not list(tmp_path.glob('*.part'))


def test_failed_atomic_replace_keeps_original_journal(tmp_path, monkeypatch):
    file = log(tmp_path, 'steps')
    before = file.read_bytes()

    def replace_failure(*args):
        raise OSError('simulated rename failure')

    monkeypatch.setattr('tomato_cv.run_state.os.replace', replace_failure)
    with pytest.raises(OSError, match='rename failure'):
        Journal(tmp_path, {'steps': ['step', 'loss']}, {'steps': 2})
    assert file.read_bytes() == before
    assert not list(tmp_path.glob('*.part'))


def test_partial_durable_row_is_rejected_before_recovery(tmp_path):
    file = log(tmp_path, 'steps')
    file.write_text('step,loss\n0\n1,0.1\n')
    before = file.read_bytes()
    with pytest.raises(ValueError, match='Incomplete durable journal row'):
        Journal(tmp_path, {'steps': ['step', 'loss']}, {'steps': 1})
    assert file.read_bytes() == before
