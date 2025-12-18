# emg_pipeline/clustering.py

import numpy as np
from sklearn.cluster import KMeans


def run_kmeans(X, k, n_init=20, random_state=0):
    """
    Run k-means clustering on feature matrix X.

    """
    # Run k-means clustering
    model = KMeans(
        n_clusters=k,
        n_init=n_init,
        random_state=random_state
    )

    # Get cluster labels
    labels = model.fit_predict(X)
    return labels, model