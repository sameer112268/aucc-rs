//! Function 1: input and partition validation.
//!
//! Mirrors the checks the Python reference performs before computing AUCC:
//! `check_X_y`, `LabelEncoder` and `check_number_of_labels` from scikit-learn.

use std::collections::HashSet;
use std::fmt;
use std::hash::Hash;

use ndarray::ArrayView2;

/// Errors raised while validating inputs to, or computing, AUCC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuccError {
    /// The data matrix has fewer than 3 rows or no columns.
    InvalidShape,
    /// The number of rows in the data matrix differs from the number of labels.
    LengthMismatch,
    /// The data matrix contains `NaN` or an infinite value.
    NonFiniteInput,
    /// The number of distinct labels is not in `2..n_samples`.
    InvalidNumberOfLabels,
    /// All pairwise distances are equal, so they cannot be min-max normalised.
    ZeroDistanceRange,
}

impl fmt::Display for AuccError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            AuccError::InvalidShape => {
                "invalid shape: x must have at least 3 samples and 1 feature"
            }
            AuccError::LengthMismatch => {
                "length mismatch: x and labels must have the same number of samples"
            }
            AuccError::NonFiniteInput => "non-finite input: x contains NaN or infinity",
            AuccError::InvalidNumberOfLabels => {
                "invalid number of labels: must be between 2 and n_samples - 1 (inclusive)"
            }
            AuccError::ZeroDistanceRange => {
                "zero distance range: all pairwise distances are equal"
            }
        };
        f.write_str(msg)
    }
}

impl std::error::Error for AuccError {}

/// Validates the data matrix `x` (`n_samples` x `n_features`) and its cluster
/// `labels`, returning `(n_samples, n_labels)` on success.
///
/// Every distinct label value counts as a cluster, including the `-1` noise
/// label produced by DBSCAN, exactly as scikit-learn's `LabelEncoder` does.
pub fn validate_inputs<L: Eq + Hash>(
    x: ArrayView2<f64>,
    labels: &[L],
) -> Result<(usize, usize), AuccError> {
    let n_samples = x.nrows();

    if n_samples != labels.len() {
        return Err(AuccError::LengthMismatch);
    }
    if n_samples < 3 || x.ncols() < 1 {
        return Err(AuccError::InvalidShape);
    }
    if !x.iter().all(|v| v.is_finite()) {
        return Err(AuccError::NonFiniteInput);
    }

    let n_labels = labels.iter().collect::<HashSet<&L>>().len();
    if n_labels < 2 || n_labels >= n_samples {
        return Err(AuccError::InvalidNumberOfLabels);
    }

    Ok((n_samples, n_labels))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn valid_inputs_return_samples_and_labels() {
        let x = array![[0.0, 0.0], [0.1, 0.2], [5.0, 5.0], [5.1, 4.9]];
        let labels = [0, 0, 1, 1];
        assert_eq!(validate_inputs(x.view(), &labels), Ok((4, 2)));
    }

    #[test]
    fn dbscan_noise_label_counts_as_distinct_label() {
        let x = array![[0.0, 0.0], [0.1, 0.2], [5.0, 5.0], [5.1, 4.9], [9.0, 9.0]];
        let labels: [i32; 5] = [0, 0, 1, 1, -1];
        assert_eq!(validate_inputs(x.view(), &labels), Ok((5, 3)));

        // Noise plus a single cluster is still two labels, hence valid.
        let labels: [i32; 5] = [0, 0, 0, 0, -1];
        assert_eq!(validate_inputs(x.view(), &labels), Ok((5, 2)));
    }

    #[test]
    fn single_cluster_is_rejected() {
        let x = array![[0.0, 0.0], [0.1, 0.2], [5.0, 5.0], [5.1, 4.9]];
        let labels = [7, 7, 7, 7];
        assert_eq!(
            validate_inputs(x.view(), &labels),
            Err(AuccError::InvalidNumberOfLabels)
        );
    }

    #[test]
    fn all_singletons_are_rejected() {
        let x = array![[0.0, 0.0], [0.1, 0.2], [5.0, 5.0], [5.1, 4.9]];
        let labels = [0, 1, 2, 3];
        assert_eq!(
            validate_inputs(x.view(), &labels),
            Err(AuccError::InvalidNumberOfLabels)
        );
    }

    #[test]
    fn nan_input_is_rejected() {
        let x = array![[0.0, 0.0], [0.1, f64::NAN], [5.0, 5.0], [5.1, 4.9]];
        let labels = [0, 0, 1, 1];
        assert_eq!(
            validate_inputs(x.view(), &labels),
            Err(AuccError::NonFiniteInput)
        );
    }
}
