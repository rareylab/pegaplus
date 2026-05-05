import numpy as np
from sklearn.cluster import kmeans_plusplus, KMeans


def kmeans_plusplus(X: np.ndarray, n_clusters: int, random_seed = 0) -> np.array:
    clf = KMeans(n_clusters=n_clusters, init='k-means++',random_state=random_seed)
    clf.fit(X)
    return clf.labels_
