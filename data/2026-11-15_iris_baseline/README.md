# 2026-11-15: Fisher Iris baseline dataset

The benchmark dataset used to produce the golden reference AUCC score.

| Property | Value |
|---|---|
| Source | `sklearn.datasets.load_iris` (scikit-learn 1.9.1) |
| Samples (n) | 150 |
| Features (d) | 4 (sepal length, sepal width, petal length, petal width, in cm) |
| Classes / clusters (k) | 3 (setosa, versicolor, virginica; 50 samples each) |
| Original reference | R. A. Fisher (1936), "The use of multiple measurements in taxonomic problems", *Annals of Eugenics* 7(2): 179–188 |

## How it is used

The data is not stored here. It ships with scikit-learn and is loaded at runtime by
`src/python/aucc_use.py`:

```python
X, y = datasets.load_iris(return_X_y=True)
```

The script clusters `X` with `KMeans(n_clusters=3, random_state=1, n_init='auto')`
and scores the partition with AUCC (Euclidean distance). The ground-truth labels `y`
are not used by AUCC, which is an internal (relative) validation measure.

Resulting experiment: `results/2026-11-15_python_iris_baseline/`.
