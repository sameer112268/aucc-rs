//! Function 3: binary pair labeling, parallel sorting and tie-aware ROC-AUC.
//!
//! Mirrors these lines of the Python reference (`bin/python/aucc.py`):
//!
//! ```python
//! pairwise_labels = 1 - pdist(np.matrix(labels).transpose(), 'hamming')
//! return roc_auc_score(pairwise_labels, pairwise_distances)
//! ```
//!
//! The ROC-AUC is the exact trapezoidal area under the ROC curve built by
//! `sklearn.metrics.roc_curve`: every distinct similarity value is one
//! threshold, so pairs with tied similarities move the curve along a diagonal
//! ("walk along the diagonal", Jaskowiak et al. 2022, Section 3.3) and get half
//! credit, as in `sklearn.metrics.roc_auc_score`.
//!
//! This is written here rather than taken from a crate: see `doc/README.md`
//! for the crates evaluated on docs.rs and why none was adopted.

use rayon::prelude::*;

use crate::validation::AuccError;

/// Condensed binary pair labels: one entry per pair `(i, j)` with
/// `0 <= i < j < n`, in row-major order (the `pdist` layout), together with
/// the number of positive and negative pairs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairLabels {
    labels: Vec<bool>,
    pos_total: usize,
    neg_total: usize,
}

impl PairLabels {
    /// The condensed labels: `true` if both points of the pair share a cluster.
    pub fn labels(&self) -> &[bool] {
        &self.labels
    }

    /// Number of positive (intra-cluster) pairs, `P`.
    pub fn pos_total(&self) -> usize {
        self.pos_total
    }

    /// Number of negative (inter-cluster) pairs, `M - P`.
    pub fn neg_total(&self) -> usize {
        self.neg_total
    }
}

impl From<Vec<bool>> for PairLabels {
    /// Wraps already-condensed binary labels, counting positives and negatives.
    fn from(labels: Vec<bool>) -> Self {
        let pos_total = labels.par_iter().filter(|&&is_pos| is_pos).count();
        let neg_total = labels.len() - pos_total;
        Self {
            labels,
            pos_total,
            neg_total,
        }
    }
}

/// Step A: condensed binary cluster labels of all `M = n(n - 1) / 2` pairs.
///
/// Entry `(i, j)` is `true` if `labels[i] == labels[j]` (an intra-cluster
/// pair) and `false` otherwise, in the same row-major order as
/// [`crate::distance::pairwise_similarities`] and `pdist(..., 'hamming') == 0`.
/// Rows are generated in parallel; `collect` keeps the order.
pub fn pairwise_cluster_labels<L: Eq + Sync>(labels: &[L]) -> PairLabels {
    let n = labels.len();
    let pair_labels: Vec<bool> = (0..n)
        .into_par_iter()
        .flat_map_iter(|i| ((i + 1)..n).map(move |j| labels[i] == labels[j]))
        .collect();
    PairLabels::from(pair_labels)
}

/// Steps B and C: ROC-AUC of the pair similarities against the pair labels.
///
/// Sorts the `(similarity, is_positive)` pairs by descending similarity in
/// parallel, then integrates the ROC curve in one `O(M)` pass. Each group of
/// exactly equal similarities is one threshold (the breakpoints of
/// `np.diff(y_score)` in `roc_curve`); a group with `tp_delta` positives and
/// `fp_delta` negatives adds the trapezoid
/// `0.5 * (fp_delta / N) * ((tp_prev + tp_curr) / P)`.
///
/// # Errors
///
/// - [`AuccError::LengthMismatch`] if `similarities` and `pair_labels` differ
///   in length.
/// - [`AuccError::InvalidNumberOfLabels`] if there are no positive or no
///   negative pairs (the ROC curve is undefined). [`crate::validation`]
///   already rules this out for `2 <= k <= n - 1` clusters.
pub fn roc_auc_from_similarities(
    similarities: &[f64],
    pair_labels: &PairLabels,
) -> Result<f64, AuccError> {
    if similarities.len() != pair_labels.labels.len() {
        return Err(AuccError::LengthMismatch);
    }
    let (pos_total, neg_total) = (pair_labels.pos_total, pair_labels.neg_total);
    if pos_total == 0 || neg_total == 0 {
        return Err(AuccError::InvalidNumberOfLabels);
    }

    // Step B: pair scores with labels and sort by descending similarity.
    let mut scored: Vec<(f64, bool)> = similarities
        .par_iter()
        .copied()
        .zip(pair_labels.labels.par_iter().copied())
        .collect();
    scored.par_sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    // Step C: one pass over the tied threshold groups.
    let (mut tp_prev, mut fp_prev) = (0usize, 0usize);
    let mut area = 0.0_f64;
    let mut start = 0;
    while start < scored.len() {
        let group_sim = scored[start].0;
        let mut end = start;
        let (mut tp_curr, mut fp_curr) = (tp_prev, fp_prev);
        while end < scored.len() && scored[end].0 == group_sim {
            if scored[end].1 {
                tp_curr += 1;
            } else {
                fp_curr += 1;
            }
            end += 1;
        }
        area += 0.5 * ((fp_curr - fp_prev) as f64 / neg_total as f64)
            * ((tp_curr + tp_prev) as f64 / pos_total as f64);
        tp_prev = tp_curr;
        fp_prev = fp_curr;
        start = end;
    }

    Ok(area)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn bools(v: &[u8]) -> PairLabels {
        PairLabels::from(v.iter().map(|&b| b == 1).collect::<Vec<_>>())
    }

    #[test]
    fn pair_labels_are_condensed_row_major() {
        // Pairs: (0,1) (0,2) (0,3) (1,2) (1,3) (2,3)
        let pl = pairwise_cluster_labels(&["a", "a", "b", "b"]);
        assert_eq!(pl.labels(), &[true, false, false, false, false, true]);
        assert_eq!((pl.pos_total(), pl.neg_total()), (2, 4));
    }

    #[test]
    fn perfect_separation_gives_one() {
        let sims = [0.9, 0.8, 0.3, 0.2, 0.1, 0.7];
        let auc = roc_auc_from_similarities(&sims, &bools(&[1, 1, 0, 0, 0, 1])).unwrap();
        assert_relative_eq!(auc, 1.0, epsilon = 1e-15);
    }

    #[test]
    fn inverted_separation_gives_zero() {
        let sims = [0.1, 0.2, 0.8, 0.9, 0.7, 0.3];
        let auc = roc_auc_from_similarities(&sims, &bools(&[1, 1, 0, 0, 0, 1])).unwrap();
        assert_relative_eq!(auc, 0.0, epsilon = 1e-15);
    }

    #[test]
    fn tied_scores_match_sklearn() {
        // roc_auc_score([1,1,0,0,1,0], [0.9,0.5,0.5,0.5,0.2,0.1]) == 0.6666666666666666
        let sims = [0.9, 0.5, 0.5, 0.5, 0.2, 0.1];
        let auc = roc_auc_from_similarities(&sims, &bools(&[1, 1, 0, 0, 1, 0])).unwrap();
        assert_relative_eq!(auc, 2.0 / 3.0, epsilon = 1e-15);
    }

    #[test]
    fn jaskowiak_2022_table_1_ties() {
        // Section 3.3, Table 1: walking along the diagonal gives 8/9 (0.8888).
        let sims = [0.75, 0.50, 0.50, 0.50, 0.25, 0.20];
        let auc = roc_auc_from_similarities(&sims, &bools(&[1, 0, 1, 1, 0, 0])).unwrap();
        assert_relative_eq!(auc, 8.0 / 9.0, epsilon = 1e-15);
    }

    #[test]
    fn all_tied_gives_one_half() {
        let sims = [0.4; 6];
        let auc = roc_auc_from_similarities(&sims, &bools(&[1, 0, 1, 0, 0, 1])).unwrap();
        assert_relative_eq!(auc, 0.5, epsilon = 1e-15);
    }

    #[test]
    fn jaskowiak_2022_figure_2_toy_example() {
        // Figure 2: 7 objects a..g, clusters {a, b, c, d} and {e, f, g}.
        // Condensed similarities ab, ac, ..., fg as printed in the figure.
        let sims = [
            0.82, 0.72, 0.35, 0.05, 0.03, 0.00, // a-b..a-g
            0.72, 0.52, 0.23, 0.20, 0.18, // b-c..b-g
            0.45, 0.14, 0.15, 0.09, // c-d..c-g
            0.68, 0.68, 0.63, // d-e..d-g
            0.91, 0.95, // e-f, e-g
            0.90, // f-g
        ];
        let pl = pairwise_cluster_labels(&[0, 0, 0, 0, 1, 1, 1]);
        assert_eq!((pl.pos_total(), pl.neg_total()), (9, 12));
        let auc = roc_auc_from_similarities(&sims, &pl).unwrap();
        assert_relative_eq!(auc, 11.0 / 12.0, epsilon = 1e-15);
    }

    #[test]
    fn length_mismatch_is_rejected() {
        assert_eq!(
            roc_auc_from_similarities(&[0.1, 0.2], &bools(&[1, 0, 1])),
            Err(AuccError::LengthMismatch)
        );
    }

    #[test]
    fn single_class_is_rejected() {
        assert_eq!(
            roc_auc_from_similarities(&[0.1, 0.2, 0.3], &bools(&[1, 1, 1])),
            Err(AuccError::InvalidNumberOfLabels)
        );
    }
}
