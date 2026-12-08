# aucc-rs

High-performance Rust port of the Area Under the ROC Curve for Clustering (AUCC) metric,
following the Python reference implementation
[`pajaskowiak/aucc`](https://github.com/pajaskowiak/aucc).

## Repository structure

The layout follows William Stafford Noble (2009),
"A Quick Guide to Organizing Computational Biology Projects",
*PLoS Comput Biol* 5(7): e1000424 (Figure 1).

```
aucc-rs/
├── doc/        Documentation: scientific diary link and crate architecture
├── data/       Datasets, one dated directory each, with a README
│   └── 2026-11-15_iris_baseline/
├── src/        Source code
│   └── rust/     The aucc_rs Rust crate (Cargo.toml, src/lib.rs, src/validation.rs, src/distance.rs)
├── bin/        Executable and auxiliary scripts
│   ├── python/   Python reference implementation (aucc.py, aucc_use.py, requirements.txt)
│   └── run_python_baseline.sh
└── results/    Experiments, one dated directory each, with a runall.sh driver
    └── 2026-11-15_python_iris_baseline/
```

## Running the Rust tests

```sh
cd src/rust
cargo test
```

## Running the Python baseline

Set up the virtual environment once:

```sh
python3 -m venv bin/python/.venv
bin/python/.venv/bin/pip install -r bin/python/requirements.txt
```

Then, from the repository root:

```sh
bin/run_python_baseline.sh                          # prints the Iris AUCC score
results/2026-11-15_python_iris_baseline/runall.sh   # reproduces the experiment and checks it against baseline_score.txt
```

The expected score is `0.956229630094003`.
