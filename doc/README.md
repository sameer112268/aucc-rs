# doc/

Documentation for the `aucc-rs` Master's thesis project (Data Science,
supervised by Prof. Davide Chicco).

## Scientific diary

The day-by-day lab notebook (decisions, experiments, results, next steps) is kept
in Google Docs:

https://docs.google.com/document/d/1w3o6O7tSdOQnK_F6NSzQFDydwrLtEdtke3adwsYESzQ/edit?usp=sharing

## Crate architecture

`aucc-rs` ports the AUCC metric (Area Under the ROC Curve for Clustering) from the
Python reference implementation [`pajaskowiak/aucc`](https://github.com/pajaskowiak/aucc)
to Rust. The port is built one function at a time, and each function is checked
against the Python baseline in `src/python/`.

| Component | Location | Status |
|---|---|---|
| Python reference (`aucc.py`, `aucc_use.py`) | `src/python/` | Golden baseline |
| Crate root | `src/rust/src/lib.rs` | Re-exports modules |
| Function 1: input and partition validation | `src/rust/src/validation.rs` | Implemented, 5 unit tests |
| Function 2 onward | — | Not started |

### Function 1: `validation`

Mirrors the scikit-learn checks the Python reference runs before computing AUCC
(`check_X_y`, `LabelEncoder`, `check_number_of_labels`):

- `validate_inputs<L: Eq + Hash>(...)` validates the data matrix and the partition
  labels and encodes the labels.
- `AuccError` is the error type for rejected inputs (for example NaN values, a
  single cluster, or all-singleton partitions).

### Dependencies

- `ndarray` 0.16: n-dimensional arrays
- `rayon` 1.10: data parallelism
- `approx` 0.5 (dev): floating-point assertions in tests
