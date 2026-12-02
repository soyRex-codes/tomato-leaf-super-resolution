# Maintained runtime and historical experiment

## Maintained environment

The default installation uses Python 3.11, PyTorch 2.15.0, TorchVision 0.29.2, Pillow 13.0.0 and pytest 9.2.0. The remaining numerical dependencies retain their declared versions. A fresh Mac lock and CI dependency audit accompany this profile.

Data-free tests validate software behavior in this environment. They do not establish MPS/CUDA training performance, exact equivalence with the original optimizer trajectory, or reproduction of the published accuracy and PSNR. Run all data, model and recovery gates before new full training. Keep new experiment outputs separate.

The coordinator uses POSIX file locking. Supported operating environments are macOS and Linux, including WSL2; native Windows execution is not supported.

## Historical measurements

The published November 2026 results used Python 3.11.14, PyTorch 2.4.0, TorchVision 0.19.0, Pillow 11.0.0 and Apple M4/MPS. The original numerical source and dependency lock are preserved at the [initial import commit](https://github.com/soyRex-codes/tomato-leaf-super-resolution/tree/2feaaccf0a00991426ddcdeedafc987075819a44).

For exact historical inspection, use a separate checkout of that commit, its recorded dependency lock and trusted original data/checkpoints. Do not downgrade the maintained environment in place. Checkpoint metadata intentionally checks source and version fingerprints, so a mismatched runtime is rejected; do not rewrite those hashes or bypass the guard to make an old checkpoint load.

The historical profile is reference material, not a safe environment for arbitrary downloaded models. Run it only in isolation with trusted original artifacts and do not expose it through a service. Check [SECURITY.md](../SECURITY.md) before working with serialized checkpoints.

The historical CSVs and their source hashes remain unchanged. Updating dependencies does not retroactively produce new scientific results.
