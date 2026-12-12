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
| Function 3: pair labeling, parallel sorting, trapezoidal ROC-AUC | `src/rust/src/roc.rs` | Implemented, 9 unit tests |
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

### Function 3: `roc`

Mirrors the pair labeling and the `roc_auc_score` call in `aucc.py`:

- `pairwise_cluster_labels(labels)` returns a `PairLabels`. It holds the condensed
  binary label of every pair `(i, j)` with `0 <= i < j < n`: `true` if both points
  are in the same cluster. It also holds the number of positive pairs `P` and
  negative pairs `N = M - P`. The order matches `pdist(labels, 'hamming') == 0` and
  the vector from Function 2.
- `roc_auc_from_similarities(similarities, &pair_labels)` sorts the
  `(similarity, label)` pairs by descending similarity in parallel. It uses
  `rayon`'s `par_sort_unstable_by` with `f64::total_cmp`.
- It then integrates the ROC curve in one `O(M)` pass. Each group of exactly equal
  similarities is one threshold, like the `np.diff(y_score)` breakpoints in
  `sklearn.metrics.roc_curve`. A group adds the trapezoid
  `0.5 * (fp_delta / N) * ((tp_prev + tp_curr) / P)`. Tied pairs therefore move the
  curve diagonally and get half credit (Jaskowiak et al. 2022, Section 3.3).
- It returns `AuccError::LengthMismatch` if the two inputs differ in length, and
  `AuccError::InvalidNumberOfLabels` if there are no positive or no negative pairs.
  Function 1 already rules out the second case.
- The unit tests check:
  - perfect separation (1.0) and inverted separation (0.0);
  - all-tied similarities (0.5);
  - a tie case checked against `sklearn.metrics.roc_auc_score` (2/3);
  - Table 1 of Jaskowiak et al. (2022) (8/9);
  - the Figure 2 toy example from the same paper (11/12 = 0.9167);
  - the pair-label order and both error cases.

#### Crates evaluated on docs.rs (December 2026)

Before writing this function, existing ROC-AUC crates were checked. Each candidate
was run on the four tie cases above:

| Crate | Ties handled correctly | Why it was not adopted |
|---|---|---|
| `linfa` 0.8.1 | Yes, but in `f32` | `f32` only, so no exact `f64` parity. It silently drops negative scores. Full ML framework (30 crates). |
| `smartcore` 0.4.10 | Yes, exact (mid-rank Mann-Whitney) | Full ML framework (21 crates). It panics on labels other than 0/1. Sequential sort. |
| `classifier-measures` 0.4.3 | Yes (sklearn's algorithm) | Unmaintained: last release in September 2017. Sequential sort. |
| `rtemis` 0.1.0 | Yes, exact | First and only release on 2026-11-10, 22 downloads. No maintenance record yet. |
| `rune-ml-metrics` 0.1.0 | Yes, per its docs | First and only release on 2026-11-20, 46 downloads. |
| `scirs2-metrics`, `sklears-metrics` | Not tested | Framework crates with about 140 crates in their dependency trees. |

None of them is lightweight, maintained and parallel at the same time, so the
function is written here: about 60 lines, with no dependencies beyond `rayon`.
`rtemis` is the closest fit and is worth checking again once it has a release
history.

### Dependencies

- `ndarray` 0.16: n-dimensional arrays
- `distances` 1.8: Euclidean distance (`distances::vectors::euclidean`)
- `rayon` 1.10: data parallelism
- `approx` 0.5 (dev): floating-point assertions in tests
