# doc/

Documentation for the `aucc-rs` Master's thesis project (Data Science,
supervised by Prof. Davide Chicco).

## Crate architecture

`aucc-rs` ports the AUCC metric (Area Under the ROC Curve for Clustering) from the
Python reference implementation [`pajaskowiak/aucc`](https://github.com/pajaskowiak/aucc)
to Rust. The port is built one function at a time, and each function is checked
against the Python baseline in `bin/python/`.

| Component | Location | Status |
|---|---|---|
| Python reference (`aucc.py`, `aucc_use.py`) | `bin/python/` | Golden baseline |
| Crate root | `src/rust/src/lib.rs` | Re-exports modules |
| Function 1: input and partition validation | `src/rust/src/validation.rs` | Implemented, 5 unit tests |
| Function 2: condensed pairwise similarities | `src/rust/src/distance.rs` | Implemented, 3 unit tests |
| Function 3: pair labeling, parallel sorting, trapezoidal ROC-AUC | `src/rust/src/roc.rs` | Upcoming |
| Function 4: public `aucc` API | `src/rust/src/lib.rs` | Upcoming |

### Function 1: `validation`

Mirrors the scikit-learn checks the Python reference runs before computing AUCC
(`check_X_y`, `LabelEncoder`, `check_number_of_labels`):

- `validate_inputs` validates the data matrix and the partition labels and encodes
  the labels. It takes the data as a zero-copy `ArrayView2<f64>`.
- Unique labels are counted with a `HashSet`, so DBSCAN noise labels (`-1`) count
  as a label like any other.
- The partition must satisfy `2 <= k <= n - 1`, where `k` is the number of unique
  labels and `n` the number of samples.
- `AuccError` is the error type for rejected inputs:
  - `InvalidShape`
  - `LengthMismatch`
  - `NonFiniteInput`
  - `InvalidNumberOfLabels`
  - `ZeroDistanceRange`

### Function 2: `distance`

Mirrors `pdist` followed by the min-max distance-to-similarity scaling in `aucc.py`:

- `pairwise_similarities(x, Metric::Euclidean)` returns the condensed vector of
  pairwise similarities.
- Euclidean distance is not hand-written: each pair is computed by
  `distances::vectors::euclidean` from the external `distances` crate. Rows are
  passed as contiguous `&[f64]` slices (zero-copy via `as_slice()`), with an owned
  copy as a fallback only if a strided, non-standard view is ever passed.
- The condensed vector holds the upper triangle in row-major order, with
  `M = n(n - 1) / 2` entries, the same layout as `scipy.spatial.distance.pdist`.
- Distances are computed in parallel across cores with `rayon`.
- Distances are min-max scaled into similarities in `[0.0, 1.0]`. If all distances
  are equal, the function returns `AuccError::ZeroDistanceRange`.

### Dependencies

- `ndarray` 0.16: n-dimensional arrays
- `distances` 1.8: Euclidean distance (`distances::vectors::euclidean`)
- `rayon` 1.10: data parallelism
- `approx` 0.5 (dev): floating-point assertions in tests
