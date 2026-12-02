# Reproducing the experiments

Team: Girishya, G; Kushwaha, Rajkumar.

The scientific implementation includes Python source, configurations and tests. Datasets, saved weights, full logs and raw predictions are external. A small set of historical summary tables and generated charts is included for inspection.

## Environment

Use Python 3.11 on macOS or Linux/WSL2. The maintained environment is specified in `pyproject.toml` and `requirements-lock-macos.txt`; it uses PyTorch 2.15.0 / TorchVision 0.29.2. These instructions create a new reproduction and do not assert that its scores equal the historical measurements.

For the original PyTorch 2.4.0 / TorchVision 0.19.0 execution contract, use the original source commit and trusted original artifacts as described in [RUNTIME.md](RUNTIME.md). The historical checkpoint loader has known vulnerabilities; it is not the recommended default environment. CUDA and Metal must pass diagnostics on the runtime used; unit tests do not certify full GPU training.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pip check
python -m pytest -m 'not integration' -q
```

The scientific tests above run without datasets or pretrained downloads. Data-dependent tests carry the `integration` marker. Run the full suite after acquisition.

## Data acquisition and locked partitions

```sh
python scripts/acquire_data.py --dataset all
python scripts/prepare_leaf_splits.py
python scripts/compute_train_statistics.py
python scripts/check_sr_data.py
python scripts/check_dataloaders.py
python scripts/check_environment.py
python -m pytest --junitxml=artifacts/checks/tests.xml -q
python scripts/check_readiness.py
```

The acquisition utility downloads the original color tomato subset, grouping metadata, DIV2K LR/HR pairs and scale-specific Set5/Set14 pairs from pinned upstream sources. Acquisition requires internet access, sufficient disk space, and time. See `scripts/acquire_data.py` for revisions and SHA verification. Generated data, manifests and full experiment outputs belong in ignored local directories. Only the curated historical summaries and charts are versioned.

`configs/leaf_scope.json` declares the eight categories with verified physical-leaf metadata. Split seed 42 and grouped allocation are fixed. Do not resplit to improve scores. Source configurations store a class-map hash; the preparation stage regenerates the deterministic map and loaders verify it.

## Model and runner diagnostics

Choose `cpu` for portable diagnostics, or `mps` on a supported Mac. Verify the actual backend intended for full training.

```sh
python scripts/create_experiment_configs.py
python scripts/check_models.py --device mps --verify-reference-weights
python scripts/check_tiny_learning.py --device mps
python scripts/check_recovery.py --device mps
python scripts/check_data_recovery.py --device mps
python scripts/check_stage_02_readiness.py
python scripts/verify_formal_runners.py --device mps
python scripts/check_stage_03_readiness.py
```

Use `python scripts/verify_formal_runners.py --help` to inspect available backend options before a different runtime. Readiness checks reject absent or stale diagnostics. Exact mid-epoch replay supports zero loader workers. Native Metal dropout is replaced only in the small custom classifier head with a checkpointed CPU random mask to support replay in the tested runtime.

## Train and validate

Most implementation lives in `src/tomato_cv/*.py`; `scripts/*.py` provide command-line interfaces. Classification configs C01-C06 implement six custom conditions; B01/B02 declare ImageNet-pretrained torchvision references. Four SR configs compare direct and bicubic-correction FSRCNN-style models at 2x and 3x.

```sh
python scripts/train_classifier.py --config configs/experiments/C01.json --device mps --smoke
python scripts/train_sr.py --config configs/experiments/S-B2.json --device mps --smoke

python scripts/train_classifier.py --config configs/experiments/C01.json --device mps
python scripts/train_sr.py --config configs/experiments/S-B2.json --device mps
python scripts/start_experiment_queue.py --device mps
python scripts/watch_training.py
```

The queue runs all declared formal configurations serially. Run it once rather than also launching individual full jobs. Resume an interrupted run with its `last.pt` and unchanged configuration. See each script's `--help` for parameters. Smoke models are diagnostics and cannot be released for final scoring.

An optional lossless SR cache can be generated with `python scripts/build_sr_pixel_cache.py`; without a cache the loader uses PNG inputs. Create the cache before a formal run and reverify runners so the source/data contract remains fixed.

## Frozen release and final evaluation

Choose checkpoints using validation only. A release is immutable and records checkpoint hashes. The release utility compares all supplied classifier candidates and retains the validation winner, plus supplied SR models.

```sh
python scripts/freeze_release.py --run artifacts/runs/YOUR_QUEUE/C01 --run artifacts/runs/YOUR_QUEUE/C02 --run artifacts/runs/YOUR_QUEUE/C03 --run artifacts/runs/YOUR_QUEUE/C04 --run artifacts/runs/YOUR_QUEUE/C05 --run artifacts/runs/YOUR_QUEUE/C06 --run artifacts/runs/YOUR_QUEUE/B01 --run artifacts/runs/YOUR_QUEUE/B02 --run artifacts/runs/YOUR_QUEUE/S-A2 --run artifacts/runs/YOUR_QUEUE/S-B2 --run artifacts/runs/YOUR_QUEUE/S-A3 --run artifacts/runs/YOUR_QUEUE/S-B3 --output artifacts/releases/final.json
python scripts/run_final_evaluation.py --release artifacts/releases/final.json --output artifacts/evaluations/final --device mps
mkdir -p docs
python scripts/build_final_evaluation_report.py --output artifacts/evaluations/final --device mps
python scripts/prepare_submission_evidence.py --evaluations artifacts/evaluations/final
```

Replace `YOUR_QUEUE` with the actual generated queue folder. No trained checkpoint or past experiment result is bundled, so final evaluation requires completing the training stages first. The source-only scripts regenerate the experiment outputs. The evidence generator includes every Set5 comparison, all learning curves and fixed classifier example grids. Some presentation/report authoring uses separate local tooling and is not needed to run the scientific implementation.

## Paired leaf recognition experiment

This extension tests the proposal question using the already frozen B02 classifier and all four SR models. It changes no weights. Keep the eight verified categories and locked split groups. The protocol follows the technical implementation plan: canonical RGB 252x252; antialiased bicubic reduction to 126x126 or 84x84; matched bilinear/bicubic/A/B Y reconstruction; common bicubic color; common 224x224 classifier transform.

```sh
python scripts/evaluate_downstream.py --output artifacts/evaluations/paired --release artifacts/releases/final.json --proposal docs/paired_protocol.md --device mps
python scripts/evaluate_downstream.py --output artifacts/evaluations/paired --split val
python scripts/evaluate_downstream.py --output artifacts/evaluations/paired --split test
python scripts/build_downstream_analysis.py --evaluation artifacts/evaluations/paired
```

The first command commits an immutable protocol and source fingerprints. Validation must reproduce the original clean checkpoint accuracy and macro F1 before test is allowed. The runner also verifies that the clean test predictions reproduce `artifacts/evaluations/primary_final_20261130/B02_test/predictions.csv`. For a fresh reproduction, copy the newly generated frozen classifier prediction CSV to that declared reference path before the paired test command. Keep its original predictions unchanged. For example, create `artifacts/evaluations/primary_final_20261130/B02_test/` and copy `artifacts/evaluations/final/B02_test/predictions.csv` there. This verifies the clean path against an independently run final evaluation. The present experiment is intentionally tied to the validation-selected B02 release and uses its original published reference predictions. It is not a generic automatic model-selection routine.

Outputs include all nine conditions per photo, full probability vectors, per-class recalls/confusion counts, leaf PSNR/SSIM, corrected and introduced errors, and paired cluster bootstrap intervals. The latter use 2,000 resamples, seed 42, and locked split groups. B at each factor is the primary contrast; all intervals are descriptive and unadjusted for multiple comparisons. Clean test access predates this downstream extension and must not be described as a newly untouched partition. No downstream tuning or leaf SR fine-tuning is allowed. Full generated outputs and every model weight are excluded; curated historical summaries are versioned separately.

## Evaluation contract

Classifier inputs use deterministic RGB geometry and their declared normalization. Accuracy, macro F1 and confusion counts use saved predictions. Test selection is prohibited.

SR converts float RGB in [0,1] with scikit-image RGB-to-YCbCr and divides Y code values by 255. Predictions are clipped to [0,1]. Border removal equals the factor. PSNR uses peak 1, float64 CPU arithmetic and arithmetic averaging of per-image dB scores. SSIM uses an 11x11 Gaussian window, sigma 1.5, population covariance and data range 1. Bilinear and bicubic use fixed scikit-image resize operators. RGB display uses bicubic chroma. Keep these conventions unchanged across methods.

## Attribution

See `THIRD_PARTY.md` for method and data sources. The custom scientific implementation is project-authored; residual learning and FSRCNN architecture ideas are established prior work. Torchvision supplies the declared pretrained reference implementations and weights. External dataset and library terms remain with their upstream owners.
