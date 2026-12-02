from tomato_cv.splits import UnionFind, assign_splits, audit_splits, resolve_leaf_id
import pytest


def fixture_rows():
    return [{'path': f'{label}/{i}/{j}.jpg', 'class_name': label, 'leaf_id': f'{label}:{i}',
        'split_group': f'{label}:{i}', 'file_sha256': f'{label}:{i}:{j}', 'rgb_sha256': f'{label}:{i}:{j}'}
        for label in ['A', 'B'] for i in range(40) for j in range(1+i%3)]


def test_split_repeatability_and_indivisible_groups():
    a = assign_splits(fixture_rows())
    assert a == assign_splits(list(reversed(fixture_rows())))
    assert a != assign_splits(fixture_rows(), seed=43)
    assert audit_splits(a)['status'] == 'passed'


def test_leakage_is_rejected():
    rows = assign_splits(fixture_rows())
    rows[0]['file_sha256'] = next(r['file_sha256'] for r in rows if r['split'] != rows[0]['split'])
    with pytest.raises(ValueError, match='leakage'): audit_splits(rows)


def test_unknown_leaf_is_not_silently_accepted():
    mapping = {'rs_hl 123': ['Tomato___healthy:::1.0']}
    assert resolve_leaf_id('uuid___RS_HL 123.JPG', 'Tomato___healthy', mapping) == 'Tomato___healthy:::1.0'
    with pytest.raises(ValueError): resolve_leaf_id('uuid___RS_HL 124.JPG', 'Tomato___healthy', mapping)


def test_union_find_transitive():
    uf = UnionFind()
    uf.union('d', 'c'); uf.union('b', 'a'); uf.union('c', 'a')
    assert len({uf.find(x) for x in 'abcd'}) == 1


def test_conflicting_labels_cannot_share_group():
    rows = fixture_rows(); rows[0]['split_group'] = 'B:0'
    with pytest.raises(ValueError, match='conflicting'): assign_splits(rows)
