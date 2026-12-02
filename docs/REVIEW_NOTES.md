# Repository review: reproduction and recovery

The first maintenance review reproduced fresh-clone and recovery failures using temporary files, mocked downloads and mocked training processes. It does not rerun or revise the original scientific results.

## Fixed behavior

- DIV2K and benchmark-only acquisition create their own metadata directory before saving provenance. They no longer depend on running PlantVillage acquisition first.
- The full experiment launcher supports the PNG data path without requiring the optional SR pixel cache. When a cache exists its manifest remains part of the queue contract.
- Cache/PNG equality checks use synthetic fixtures and run in data-free CI. Full integration checks no longer require building a supposedly optional multi-GB pixel cache.
- A queue outside the project is rejected on resume before the launcher opens logs or writes launch state. New-queue and resume arguments are mutually exclusive.
- Recovery validates every journal and saved row count before trimming any file. Repaired logs are written to a temporary file, flushed, synced and atomically replaced. A failed write or replacement preserves the previous file; incomplete durable rows are rejected.
- Failed best-checkpoint publication removes its temporary file and preserves the preceding published checkpoint.

The tests simulate a write interruption and a failed rename, rather than claiming to validate all hardware or power-loss failure modes. Data loading remains in the training process (`num_workers=0`, no prefetch).

## Original experiment provenance

The historical summaries under `results/summary/` retain their original imported-source hashes. They describe the completed November 2026 experiment, not a new training run using maintenance changes.

The initial publication is commit `2feaaccf0a00991426ddcdeedafc987075819a44`. Use that source version with the recorded environment and trusted original artifacts to inspect the historical execution contract. This patch changes a source file included in the checkpoint fingerprint, so attempting to load an old checkpoint from the patched tree will correctly fail the source-integrity check. New training requires rerunning the diagnostic gates. Do not rewrite historical hashes to make a mismatched checkpoint appear valid.

Models, transformations, losses, metrics, data splits, training budgets and the recorded numerical tables are unchanged by this recovery patch.
