"""File fingerprints for checkpoint data contracts and diagnostic evidence."""
from pathlib import Path
import importlib.metadata
from tomato_cv.io import file_sha256


DATA_CONTRACT_FILES = ['artifacts/manifests/leaf_splits.csv', 'artifacts/manifests/class_to_index.json',
    'artifacts/manifests/sr_pairs.csv', 'artifacts/manifests/train_normalization.json', 'configs/leaf_scope.json']


def fingerprints(root: Path, paths: list[str]) -> dict[str,str]:
    return {relative:file_sha256(root/relative) for relative in sorted(set(paths+['src/tomato_cv/provenance.py']))}


def training_metadata(root: Path) -> dict:
    runtime_sources=['src/tomato_cv/models.py','src/tomato_cv/checkpoint.py','src/tomato_cv/datasets.py',
        'src/tomato_cv/evaluation.py','src/tomato_cv/sampling.py']
    return {'data_contract_sha256': fingerprints(root,DATA_CONTRACT_FILES),
        'runtime_source_sha256': fingerprints(root,runtime_sources),
        'runtime_versions':{name:importlib.metadata.version(name).split('+')[0] for name in ['torch','torchvision','numpy','Pillow','scikit-image']}}
