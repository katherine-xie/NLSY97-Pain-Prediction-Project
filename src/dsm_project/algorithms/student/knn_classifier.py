from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class KNNClassifier(ClassifierMixin, BaseEstimator):
    """
    Binary K-nearest neighbors classifier using Euclidean distance.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbors used for voting.

    """

    def __init__(self, n_neighbors: int = 5) -> None:
        self.n_neighbors = n_neighbors

    def fit(self, X: np.ndarray, y: np.ndarray) -> KNNClassifier:
        """Store validated training features and binary labels."""
        if (
            isinstance(self.n_neighbors, (bool, np.bool_))
            or not isinstance(self.n_neighbors, (int, np.integer))
            or self.n_neighbors < 1
        ):
            raise ValueError("n_neighbors must be a positive integer")

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a nonempty 2D array")
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must contain one label per training row")
        if not np.isfinite(X).all() or not np.isin(y, [0, 1]).all():
            raise ValueError("X must be finite and y must contain only 0 or 1")
        if len(np.unique(y)) != 2:
            raise ValueError("Training data must contain both classes")
        if self.n_neighbors > len(X):
            raise ValueError("n_neighbors cannot exceed the number of training rows")

        # KNN stores training data rather than learning model coefficients.
        self.X_train_ = X.copy()
        self.y_train_ = y.astype(int, copy=True)
        self.n_features_in_ = X.shape[1]
        self.classes_ = np.array([0, 1])

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probabilities for class 0 and class 1."""
        if not hasattr(self, "X_train_"):
            raise RuntimeError("Fit the classifier before predicting")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("X must have the same number of features as training data")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        probabilities = np.empty((len(X), 2), dtype=float)

        for i, row in enumerate(X):
            # Calculate distance from this observation to all training rows.
            distances = np.linalg.norm(self.X_train_ - row, axis=1)

            # Select the k closest training observations.
            nearest = np.argsort(distances, kind="stable")[: self.n_neighbors]

            # Fraction of neighbors belonging to class 1.
            probability_one = np.mean(self.y_train_[nearest])

            probabilities[i] = [1 - probability_one, probability_one]

        return probabilities

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict binary labels; equal votes favor class 0."""
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)
