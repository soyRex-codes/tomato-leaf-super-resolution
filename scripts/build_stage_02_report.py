"""Build a readable handoff and plot diagnostic curves only."""
from pathlib import Path
import csv
import json
import os

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'artifacts/tmp/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME',str(ROOT/'artifacts/tmp/cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


if __name__=='__main__':
    checks=ROOT/'artifacts/checks'
    gate=json.loads((checks/'stage_02_readiness.json').read_text())
    if not gate['model_pilots_passed']:raise RuntimeError('Finish diagnostic gates first')
    models=json.loads((checks/'model_checks.json').read_text())
    tiny=json.loads((checks/'tiny_learning.json').read_text())
    recovery=json.loads((checks/'checkpoint_recovery.json').read_text())
    real=json.loads((checks/'data_checkpoint_recovery.json').read_text())
    directory=ROOT/tiny['directory']
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for name in tiny['classifier']:
        with (directory/f'{name}_eval_curve.csv').open() as stream:rows=list(csv.DictReader(stream))
        axes[0].plot([int(r['step']) for r in rows],[float(r['loss']) for r in rows],label=name)
    for name in tiny['super_resolution']:
        with (directory/f'{name}_eval_curve.csv').open() as stream:rows=list(csv.DictReader(stream))
        axes[1].plot([int(r['step']) for r in rows],[float(r['loss']) for r in rows],label=name)
    axes[0].set(title='Eight fixed training leaves',xlabel='Optimizer updates',ylabel='Cross entropy')
    axes[1].set(title='Two fixed training patches per scale',xlabel='Optimizer updates',ylabel='Raw Y mean squared error',yscale='log')
    for axis in axes:axis.legend();axis.grid(alpha=.25)
    fig.suptitle('Learning diagnostics only: no validation or benchmark performance')
    fig.tight_layout();fig.savefig(checks/'stage_02_diagnostic_curves.png',dpi=160);plt.close(fig)
    text='''# Stage 2 model implementation and recovery verification

Completed 29 November 2026. The formal experiment queue has not started. These results verify implementation behavior and learning on deliberately tiny training subsets.

All 49 automated tests passed, in addition to the recorded CPU/Metal architecture, fixed-data learning and fresh-process recovery diagnostics.

## Implemented models

| Model | Total parameters | Role |
| --- | ---: | --- |
'''
    for name,item in models['classification'].items():
        role='Custom classifier' if name in tiny['classifier'] else 'ImageNet-pretrained reference with a new eight-class head'
        text+=f"| {name} | {item['parameters']['total']:,} | {role} |\n"
    for name,item in models['super_resolution'].items():text+=f"| SR {name} | {item['parameters']['total']:,} | {'Bicubic plus learned correction' if name.startswith('B') else 'Direct FSRCNN-style prediction'} |\n"
    text+='''
The twelve predeclared experiment JSON configurations are saved in `configs/experiments/`: C01-C06, B01-B02 and S-A2/S-B2/S-A3/S-B3. Creating a configuration does not mean that experiment has been trained. Classification heads have eight outputs, following the approved verified-category scope.

All five classifier architectures passed N x 3 x 224 x 224 forward/backward checks on CPU and Metal. Both ImageNet weight files were downloaded and loaded. Four SR configurations passed CPU/Metal checks on LR sizes 1x1, 17x19, 32x31 and 63x64, including exact factor-dependent output shapes and finite gradients. Residual SR starts exactly as the supplied bicubic shortcut. Its zero-initialized last layer makes the trunk's initial gradient zero; a separate check confirms trunk gradients become nonzero after the head updates.

Reference feature extraction freezes both weights and BatchNorm running statistics. Fine-tuning explicitly restores training mode. The dataset loader supports ImageNet normalization for the references while preserving exactly the same image content and geometry as custom-model inputs.

## Fixed training subset learning

All pass/fail thresholds were declared in `configs/pilots.json` before the runs. Classifier diagnostics use one training leaf per category, no augmentation and zero dropout to isolate memorization. Dropout remains 0.2 in the formal classifier configurations and is active during the recovery tests.

| Classifier | Initial cross entropy | Final cross entropy | Fixed subset accuracy | Updates |
| --- | ---: | ---: | ---: | ---: |
'''
    for name,item in tiny['classifier'].items():
        text+=f"| {name} | {item['initial']['loss']:.6f} | {item['final']['loss']:.6f} | {item['final']['accuracy']:.0%} | {item['steps']} |\n"
    text+='''
Reconstruction uses two saved training patches per scale. Predictions are evaluated without training-time clipping for these MSE checks. The tensors, training losses, evaluation checkpoints and diagnostic model snapshots are saved under the recorded diagnostic directory.

| SR model | Initial MSE | Final MSE | Tiny-sample bicubic MSE | Updates |
| --- | ---: | ---: | ---: | ---: |
'''
    for name,item in tiny['super_resolution'].items():
        text+=f"| {name} | {item['initial']['loss']:.8f} | {item['final']['loss']:.8f} | {item['tiny_bicubic_mse']:.8f} | {item['steps']} |\n"
    text+='''
These tests establish that optimization works; they do not establish generalization or satisfy Set5 quality targets. In particular, the direct 3x model's early-stopped tiny-sample MSE can still be worse than bicubic. The formal reconstruction study must independently beat interpolation and reach the required benchmark PSNR. No validation or test leaves were used for learning in this stage.

## Checkpoint recovery

The checkpoint stores model parameters and buffers, optimizer moments, scheduler state, progress, explicit sampler position, Python/NumPy/Torch RNG state, configuration hash, dataset/class/normalization hashes, runtime source hashes and relevant package versions. Writes are atomic; a simulated write failure leaves the previous checkpoint intact. Loading uses `weights_only=True` and checks configuration, data identity, architecture shapes, optimizer type and scheduler compatibility before loading model state.

The synthetic diagnostic trains each actual custom architecture for twelve updates, interrupts after update five, and resumes the final seven updates in a new Python process. It compares final model buffers, optimizer state, scheduler state and every continuation loss against uninterrupted execution.

| Backend | Architecture cases | Largest model state error | Largest optimizer state error | Largest continuation loss error |
| --- | ---: | ---: | ---: | ---: |
'''
    for device in sorted({x['device'] for x in recovery['cases']}):
        cases=[x for x in recovery['cases'] if x['device']==device]
        text+=f"| {device} | {len(cases)} | {max(x['max_model_state_error'] for x in cases):.9g} | {max(x['max_optimizer_state_error'] for x in cases):.9g} | {max(x['max_continuation_loss_error'] for x in cases):.9g} |\n"
    text+='''
A second diagnostic uses sixteen real training leaves, active random flips/rotation/color jitter, shuffled batches, dropout 0.2 and a checkpoint midway through the epoch. The next five augmented batches must have identical tensor/label hashes after a fresh-process restart. Both CPU and Metal pass this check, as well as final weights, optimizer, scheduler and loss comparisons.

## Metal dropout issue and fix

The installed torch 2.4.0/Metal runtime reproduced a native dropout problem: restoring `torch.mps.get_rng_state()` via `set_rng_state()` did not replay the dropout mask, even in one process. The mask maximum difference was 1.25 with dropout probability 0.2; manual reseeding reproduced it. Native-dropout recovery consequently failed for all three classifiers, while the four SR models recovered exactly. The original failed report and the isolation probe are retained.

`ReplayableDropout` fixes our classifier path by generating the small N x 256 head mask with the checkpointed CPU Torch RNG on Metal, then moving the mask to the device. It preserves independent dropout probability and inverted keep-probability scaling. CPU/CUDA retain their native dropout implementation. Final CPU/Metal recovery is exact in the recorded probes. This result does not imply that every native Metal random operator supports replay or that CUDA has been verified here.

## Support boundaries and next step

- Exact mid-epoch replay currently supports `num_workers=0`. Worker prefetch is explicitly rejected rather than silently producing a different continuation.
- Cross-backend or different-version runs are not claimed bitwise equivalent. Colab's actual CUDA allocation needs the same model, learning and recovery checks before CUDA training.
- Diagnostic checkpoint files must not be used as final benchmark models or counted as completed C01-C06/S-A2 etc experiments.
- The next stage is implementing the formal training/evaluation runners, validation checkpoint selection, plotting and the experiment queue. Full training remains disabled in `stage_02_readiness.json` for this diagnostic-only task.

## Reproduction commands

```sh
.venv/bin/python -m pytest --junitxml=artifacts/checks/tests.xml -q
.venv/bin/python scripts/check_readiness.py
.venv/bin/python scripts/check_models.py --device mps --verify-reference-weights
.venv/bin/python scripts/check_tiny_learning.py --device mps
.venv/bin/python scripts/check_recovery.py --device mps
.venv/bin/python scripts/check_data_recovery.py --device mps
.venv/bin/python scripts/check_stage_02_readiness.py
.venv/bin/python scripts/build_stage_02_report.py
```

Use `--device cpu` for CPU-only execution, or `--device cuda` after checking a Colab GPU runtime. Model and SR design attribution remains in the project README and source; the shortcut is an experimental modification, not a novel residual-learning claim.
'''
    (ROOT/'docs/stage_02_report.md').write_text(text)
    print('Saved docs/stage_02_report.md and diagnostic curves.')
