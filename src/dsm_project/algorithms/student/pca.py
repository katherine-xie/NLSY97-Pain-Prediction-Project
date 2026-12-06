from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class PCA(TransformerMixin, BaseEstimator):
    """
    Principal component analysis using eigendecomposition
    of the covariance matrix.

    Parameters
    ----------
    n_components : int, default=2
        Number of principal components to retain.

    Attributes
    ----------
    mean_ : ndarray
        Mean of each training feature.
    components_ : ndarray
        Principal component directions.
    explained_variance_ : ndarray
        Variance explained by each retained component.
    explained_variance_ratio_ : ndarray
        Proportion of total variance explained by each
        retained component.
    n_features_in_ : int
        Number of features in the training data.
    """

    def __init__(self, n_components: int = 2) -> None:
        self.n_components = n_components

    def fit(
        self, X: np.ndarray, y: np.ndarray | None = None
    ) -> PCA:
        """Learn principal components from training data."""

        X = np.asarray(X, dtype=float)

        # Validate the input data
        if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] == 0:
            raise ValueError(
                "X must be a 2D array with at least two observations"
            )

        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        # Validate the number of components
        if (
            isinstance(self.n_components, (bool, np.bool_))
            or not isinstance(self.n_components, (int, np.integer))
            or self.n_components < 1
            or self.n_components > min(X.shape)
        ):
            raise ValueError("Invalid number of principal components")

        # Center the training data
        mean = np.mean(X, axis=0)
        X_centered = X - mean

        # Calculate the sample covariance matrix
        covariance_matrix = (
            X_centered.T @ X_centered
        ) / (X.shape[0] - 1)

        # Calculate eigenvalues and eigenvectors
        eigenvalues, eigenvectors = np.linalg.eigh(
            covariance_matrix
        )

        # Sort eigenvalues and eigenvectors in descending order
        sorted_indices = np.argsort(eigenvalues)[::-1]

        eigenvalues = eigenvalues[sorted_indices]
        eigenvectors = eigenvectors[:, sorted_indices]

        # Remove small negative eigenvalues caused by rounding
        eigenvalues = np.maximum(eigenvalues, 0.0)

        # Calculate total variance
        total_variance = np.sum(eigenvalues)

        if total_variance == 0:
            raise ValueError("PCA requires nonzero total variance")

        # Store the fitted attributes
        self.n_features_in_ = X.shape[1]
        self.mean_ = mean

        self.components_ = eigenvectors[
            :, : self.n_components
        ].T

        self.explained_variance_ = eigenvalues[
            : self.n_components
        ]

        self.explained_variance_ratio_ = (
            self.explained_variance_ / total_variance
        )

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project observations onto the principal components"""

        check_is_fitted(self, "components_")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array")

        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has an incorrect number of features")

        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        # Center observations using the training feature means
        X_centered = X - self.mean_

        # Project observations onto the principal components
        return X_centered @ self.components_.T

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """Reconstruct observations from principal component scores."""

        check_is_fitted(self, "components_")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array")

        if X.shape[1] != self.components_.shape[0]:
            raise ValueError(
                "X has an incorrect number of components"
            )

        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        # Project back into original feature space
        return X @ self.components_ + self.mean_