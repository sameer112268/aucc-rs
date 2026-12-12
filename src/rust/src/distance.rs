//! Function 2: condensed pairwise distances and similarity scaling.
//!
//! Mirrors these lines of the Python reference (`bin/python/aucc.py`):
//!
//! ```python
//! tmpdist = pdist(X, metric)
//! tmpdist = (tmpdist - np.min(tmpdist)) / (np.max(tmpdist) - np.min(tmpdist))
//! pairwise_distances = 1 - tmpdist
//! ```

use std::borrow::Cow;

use ndarray::{ArrayView1, ArrayView2};
use rayon::prelude::*;

use crate::validation::AuccError;

/// Distance metric used between data points.
///
/// The distance computation itself is delegated to the `distances` crate
/// rather than written by hand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Metric {
    /// Euclidean (L2) distance, as in `scipy.spatial.distance.pdist(X, 'euclidean')`.
    ///
    /// Computed with [`distances::vectors::euclidean`].
    Euclidean,
}

/// Borrows a row as a contiguous slice (zero-copy for standard row-major
/// arrays), falling back to an owned copy if the view is strided, so it never
/// panics on non-standard layouts.
fn row_slice<'a>(row: &'a ArrayView1<'a, f64>) -> Cow<'a, [f64]> {
    match row.as_slice() {
        Some(slice) => Cow::Borrowed(slice),
        None => Cow::Owned(row.to_vec()),
    }
}

/// Computes the condensed pairwise similarities of the rows of `x`.
///
/// Returns a vector of length `n * (n - 1) / 2` holding one value per pair
/// `(i, j)` with `0 <= i < j < n`, in row-major order (the same order as
/// `scipy.spatial.distance.pdist`). Each raw distance `d` is min-max rescaled
/// and inverted to a similarity in `[0, 1]`:
/// `1 - (d - min_dist) / (max_dist - min_dist)`.
///
/// For [`Metric::Euclidean`], each raw distance is computed by
/// [`distances::vectors::euclidean`] on the two rows as `&[f64]` slices.
///
/// # Errors
///
/// - [`AuccError::InvalidShape`] if `x` has fewer than 2 rows (no pairs).
/// - [`AuccError::ZeroDistanceRange`] if all pairwise distances are equal.
pub fn pairwise_similarities(x: ArrayView2<f64>, metric: Metric) -> Result<Vec<f64>, AuccError> {
    let n = x.nrows();
    if n < 2 {
        return Err(AuccError::InvalidShape);
    }

    // (a) Condensed upper-triangle index pairs, row-major as in `pdist`.
    let pairs: Vec<(usize, usize)> = (0..n)
        .flat_map(|i| ((i + 1)..n).map(move |j| (i, j)))
        .collect();

    // (b) Raw distances, computed in parallel. `collect` keeps the order.
    let distances: Vec<f64> = pairs
        .par_iter()
        .map(|&(i, j)| match metric {
            Metric::Euclidean => {
                let (row_i, row_j) = (x.row(i), x.row(j));
                distances::vectors::euclidean::<f64, f64>(&row_slice(&row_i), &row_slice(&row_j))
            }
        })
        .collect();

    // (c) Range of the raw distances.
    let (min_dist, max_dist) = distances
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &d| {
            (lo.min(d), hi.max(d))
        });
    let range = max_dist - min_dist;
    if range == 0.0 {
        return Err(AuccError::ZeroDistanceRange);
    }

    // (d) Rescale to [0, 1] and invert to similarity.
    Ok(distances
        .par_iter()
        .map(|&d| 1.0 - (d - min_dist) / range)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use ndarray::array;

    #[test]
    fn toy_dataset_row_major_order_and_values() {
        // Pairs in order: (0,1) (0,2) (0,3) (1,2) (1,3) (2,3)
        // Distances:        1     4     5     3     4     1   -> min 1, max 5
        let x = array![[0.0, 0.0], [0.0, 1.0], [0.0, 4.0], [0.0, 5.0]];
        let sims = pairwise_similarities(x.view(), Metric::Euclidean).unwrap();
        let expected = [1.0, 0.25, 0.0, 0.5, 0.25, 1.0];

        assert_eq!(sims.len(), expected.len());
        for (got, want) in sims.iter().zip(expected.iter()) {
            assert_relative_eq!(*got, *want, epsilon = 1e-15);
        }
    }

    #[test]
    fn output_length_is_n_choose_2() {
        // n starts at 3: with a single pair (n = 2) the distance range is always zero.
        for n in 3..=12 {
            // Row i sits at offset i^2 so the distances are not all equal.
            let x = ndarray::Array2::from_shape_fn((n, 3), |(i, k)| (i * i + k) as f64);
            let sims = pairwise_similarities(x.view(), Metric::Euclidean).unwrap();
            assert_eq!(sims.len(), n * (n - 1) / 2);
            assert!(sims.iter().all(|s| (0.0..=1.0).contains(s)));
        }
    }

    #[test]
    fn identical_points_return_zero_distance_range() {
        let x = array![[1.5, -2.0], [1.5, -2.0], [1.5, -2.0], [1.5, -2.0]];
        assert_eq!(
            pairwise_similarities(x.view(), Metric::Euclidean),
            Err(AuccError::ZeroDistanceRange)
        );
    }
}
