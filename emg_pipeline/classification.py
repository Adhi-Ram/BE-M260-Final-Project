# emg_pipeline/classification.py

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


def run_knn_classification(
    X,
    y,
    test_size=0.3,
    random_state=0,
    n_neighbors=7,
    weights="distance",
):
    """
    Train a k-NN classifier on cluster labels and return predictions.
    """

    X = np.asarray(X)
    y = np.asarray(y).astype(int)

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # Initialize and train k-NN classifier
    clf = KNeighborsClassifier(
        n_neighbors=n_neighbors,
        weights=weights,
    )

    # Fit the model and make predictions
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    # Return the trained model and datasets
    return {
        "model": clf,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
    }