# results/

Experiment outputs, one directory per experiment, named
`YYYY-MM-DD_short_description` so they sort by date (Noble, 2009).

Each experiment directory contains:

- `runall.sh`: the driver script that reproduces the experiment from scratch.
  It resolves the repository root, so it can be run from anywhere.
- the outputs it produced, plus any recorded reference values.

Details of each experiment are kept in the experiment directories and the thesis notes.

## Experiments

| Date | Directory | Summary |
|---|---|---|
| 2026-11-15 | `2026-11-15_python_iris_baseline/` | Python reference AUCC on Iris with KMeans (k=3). Golden score `0.956229630094003`, stored in `baseline_score.txt`. |
