import numpy as np

from emg_pipeline.clustering import run_kmeans
from emg_pipeline.classification import run_knn_classification

from config import FEATURE_PATH, K_FINAL


def run_model_pipeline(
    feature_path=FEATURE_PATH,
    k_final=K_FINAL,
    knn_neighbors=7,
    test_size=0.3,
    random_state=0,
    knn_weights="distance",
):
    """
    Load X, run k-means clustering, then train/test a k-NN classifier
    using cluster labels

    Returns a dict with everything needed for notebook analysis/plots
    """
    X = np.load(feature_path)

    # Clustering
    labels, kmeans_model = run_kmeans(X, k=k_final)

    # Classification (returns splits + y_pred)
    cls_results = run_knn_classification(
        X,
        labels,
        test_size=test_size,
        random_state=random_state,
        n_neighbors=knn_neighbors,
        weights=knn_weights,
    )

    return {
        "X": X,
        "k_final": k_final,
        "cluster_labels": labels,
        "kmeans_model": kmeans_model,
        "classification": cls_results, 
        "params": {
            "feature_path": feature_path,
            "knn_neighbors": knn_neighbors,
            "knn_weights": knn_weights,
            "test_size": test_size,
            "random_state": random_state,
        },
    }