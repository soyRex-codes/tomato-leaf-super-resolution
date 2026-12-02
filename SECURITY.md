# Security scope

This repository contains local research software. It does not include a hosted inference service, credentials, datasets or trained checkpoints.

## Checkpoint trust

Load only checkpoints you created or obtained from a source you trust, and verify their expected hashes. A checksum verifies identity against a trusted reference; a checksum supplied beside an untrusted file does not establish trust. `weights_only=True` reduces the deserialization surface but is not a universal safety guarantee.

The original PyTorch 2.4.0 runtime is affected by published `weights_only` checkpoint-loading vulnerabilities, including [CVE-2025-32434](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6) and [CVE-2026-24747](https://github.com/pytorch/pytorch/security/advisories/GHSA-63cw-57p8-fm3p). PyTorch also published an [arbitrary-file-read advisory patched in 2.15.0](https://github.com/pytorch/pytorch/security/advisories/GHSA-v32g-mr63-3j83). The maintained installation uses 2.15.0; the older profile is preserved only through the historical Git commit for trusted-artifact reproduction.

Source/version fingerprints prevent accidental evaluation with a different numerical contract. They are reproducibility controls, not a sandbox for malicious models. No GPU backend or historical result is certified by upgrading dependencies or passing unit tests.

## Publication and dependency checks

- Never publish credentials, raw datasets, model files or local environment state.
- Review staged changes before pushing. File-size/path checks supplement dedicated secret scanning.
- CI uses Gitleaks and audits the pinned dependency lock against known advisories. A clean scan does not prove the absence of every secret or vulnerability.
- Dependency updates must pass tests and keep historical measurements distinct from new experiments.

Do not post tokens or a working malicious payload in a public issue. If a credential is exposed, revoke or rotate it with its provider and remove it from affected history.
