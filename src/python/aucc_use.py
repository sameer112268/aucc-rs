from sklearn import datasets
from sklearn.cluster import KMeans

from aucc import aucc

# Golden reference run for the aucc-rs port.
# Adapted from aucc_use.py in pajaskowiak/aucc, which in turn follows the
# Silhouette example in scikit-learn:
# https://scikit-learn.org/stable/modules/clustering.html#silhouette-coefficient

X, y = datasets.load_iris(return_X_y=True)
kmeans_model = KMeans(n_clusters=3, random_state=1, n_init='auto').fit(X)
labels = kmeans_model.labels_
score = aucc(X, labels, metric='euclidean')
print(f"{score:.15f}")
