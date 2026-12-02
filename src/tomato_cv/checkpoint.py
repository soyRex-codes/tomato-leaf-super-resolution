"""Atomic, portable, weights-only checkpoints with explicit resume contracts."""
from __future__ import annotations
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
from typing import Any
import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng() -> dict:
    numpy_state = np.random.get_state()
    state = {'python': random.getstate(), 'numpy': [numpy_state[0], torch.from_numpy(numpy_state[1].astype(np.int64)),
        int(numpy_state[2]), int(numpy_state[3]), float(numpy_state[4])], 'torch_cpu': torch.get_rng_state()}
    if torch.backends.mps.is_available():
        state['torch_mps'] = torch.mps.get_rng_state().cpu()
    if torch.cuda.is_available():
        state['torch_cuda'] = [x.cpu() for x in torch.cuda.get_rng_state_all()]
    return state


def restore_rng(state: dict) -> list[str]:
    random.setstate(state['python'])
    np_state = state['numpy']
    np.random.set_state((np_state[0], np_state[1].numpy().astype(np.uint32), *np_state[2:]))
    torch.set_rng_state(state['torch_cpu'])
    restored = ['python', 'numpy', 'torch_cpu']
    if 'torch_mps' in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state['torch_mps']); restored.append('torch_mps')
    if 'torch_cuda' in state and torch.cuda.is_available():
        if len(state['torch_cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA RNG device count differs from the saved run')
        torch.cuda.set_rng_state_all(state['torch_cuda']); restored.append('torch_cuda')
    return restored


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _cpu_copy(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(v) for v in value)
    return copy.deepcopy(value)


def save_checkpoint(path: str | Path, *, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    scheduler: Any, config: dict, progress: dict, metadata: dict, data_state: dict | None = None) -> None:
    if not isinstance(progress.get('global_step'), int) or progress['global_step'] < 0:
        raise ValueError('Checkpoint needs a nonnegative global_step')
    # Contracts are JSON primitives. Tensor-only state makes weights_only loading possible.
    for value in (config, progress, metadata, data_state):
        json.dumps(value, allow_nan=False)
    payload = {'schema_version': 1, 'config': copy.deepcopy(config), 'config_sha256': config_hash(config),
        'metadata': copy.deepcopy(metadata), 'progress': copy.deepcopy(progress), 'data_state': copy.deepcopy(data_state),
        'model': _cpu_copy(model.state_dict()), 'optimizer': _cpu_copy(optimizer.state_dict()),
        'scheduler': None if scheduler is None else _cpu_copy(scheduler.state_dict()), 'rng': capture_rng(),
        'torch_version': str(torch.__version__), 'optimizer_class': type(optimizer).__module__ + '.' + type(optimizer).__qualname__,
        'scheduler_class': None if scheduler is None else type(scheduler).__module__ + '.' + type(scheduler).__qualname__}
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + '.', suffix='.part', delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(payload, stream)
            stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_checkpoint(path: str | Path, *, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    scheduler: Any, expected_config: dict, expected_metadata: dict, restore_random_state: bool = True) -> dict:
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('schema_version') != 1:
        raise ValueError('Unsupported checkpoint schema')
    if payload['config_sha256'] != config_hash(expected_config) or payload['config_sha256'] != config_hash(payload['config']):
        raise ValueError('Checkpoint configuration mismatch')
    if payload['metadata'] != expected_metadata:
        raise ValueError('Checkpoint data/class/provenance mismatch')
    current = model.state_dict()
    if current.keys() != payload['model'].keys() or any(current[k].shape != payload['model'][k].shape for k in current):
        raise ValueError('Checkpoint model architecture mismatch')
    if (scheduler is None) != (payload['scheduler'] is None):
        raise ValueError('Checkpoint scheduler mismatch')
    if payload['optimizer_class'] != type(optimizer).__module__ + '.' + type(optimizer).__qualname__:
        raise ValueError('Checkpoint optimizer type mismatch')
    scheduler_class = None if scheduler is None else type(scheduler).__module__ + '.' + type(scheduler).__qualname__
    if payload['scheduler_class'] != scheduler_class:
        raise ValueError('Checkpoint scheduler type mismatch')
    saved_groups, groups = payload['optimizer']['param_groups'], optimizer.state_dict()['param_groups']
    if len(saved_groups) != len(groups) or any(len(a['params']) != len(b['params']) for a, b in zip(saved_groups, groups)):
        raise ValueError('Checkpoint optimizer parameter groups differ')
    model.load_state_dict(payload['model'], strict=True)
    optimizer.load_state_dict(payload['optimizer'])
    if scheduler is not None:
        scheduler.load_state_dict(payload['scheduler'])
    restored = restore_rng(payload['rng']) if restore_random_state else []
    return {'progress': payload['progress'], 'data_state': payload['data_state'], 'restored_rng': restored,
            'torch_version': payload['torch_version']}
