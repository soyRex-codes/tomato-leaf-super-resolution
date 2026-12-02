# Contributing

Use a focused branch and pull request for each change. This repository starts from a completed research project; the initial import is not a reconstruction of its historical development commits.

1. Describe the problem and proposed change in the PR.
2. Run the data-free tests and publication check locally.
3. Push review fixes to the existing PR branch until it is merged.
4. Use a new fix PR for issues discovered after merge.

```sh
python -m pytest -m 'not integration' -q
python tools/check_publication.py
```

CI must pass before merge. Prefer squash merging and delete the merged feature branch. A teammate can provide an independent review; do not require an approval from the PR author.

## Data, secrets and outputs

Never commit credentials, `.env` files, acquired datasets, model files, environments or generated experiment directories. `.gitignore` is a first layer, not a secret scanner or a way to erase files already committed. Review the staged diff and run Gitleaks before pushing.

Only compact, reviewed evidence belongs under `results/summary/` and `assets/`. Record provenance, units, population and metric settings. Do not claim a new scientific result from a software-only CI run.

## Scientific changes

Changes to model code, preprocessing, splits, metrics or selection rules require an explicit experiment plan and new provenance. Do not overwrite the recorded original results or tune on its test partition. Label new experiments separately.

Full integration tests require the external datasets and preparation stages described in `docs/REPRODUCING.md`. Do not launch full training from a routine pull-request workflow.
