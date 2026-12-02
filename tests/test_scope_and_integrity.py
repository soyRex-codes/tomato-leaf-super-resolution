import json
from pathlib import Path
import pytest
from tomato_cv.splits import audit_splits


def test_empty_audit_cannot_pass():
    with pytest.raises(ValueError): audit_splits([])


def test_scope_has_explicit_approval_and_eight_categories():
    root = Path(__file__).resolve().parents[1]
    scope = json.loads((root / 'configs/leaf_scope.json').read_text())
    assert scope['approved_by'] == 'user'
    assert scope['policy'] == 'verified_only'
    assert len(set(scope['classes'])) == 8
    assert 'Tomato___Tomato_mosaic_virus' not in scope['classes']
