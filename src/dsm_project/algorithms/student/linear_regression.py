from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted


class LinearRegression(RegressorMixin, BaseEstimator):
    """
    Ordinary least squares linear regression using
    singular value decomposition (SVD)

    Attributes
    ----------
    coef_ : ndarray
        Learned regression coefficients
    intercept_ : float
        Learned intercept
    rank_ : int
        Numerical rank of the centered feature matrix
    n_features_in_ : int
        Number of training features
    """

    def fit(self, X: np.ndarray, y: np.ndarray) -> LinearRegression:
        """
        Learn regression coefficients and intercept
        by minimizing squared prediction errors

        Parameters
        ----------
        X : ndarray
            Training feature matrix
        y : ndarray
            Numerical target values

        Returns
        -------
        LinearRegression
            Fitted model
        """

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        # Validate inputs
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a nonempty 2D array")

        if y.shape != (X.shape[0],):
            raise ValueError("X and y must have the same number of rows")

        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X and y must contain finite values")

        # Center the features and target
        X_mean = np.mean(X, axis=0)
        y_mean = np.mean(y)

        X_centered = X - X_mean
        y_centered = y - y_mean

        # Compute singular value decomposition
        U, s, Vt = np.linalg.svd(
            X_centered, full_matrices=False
        )

        # Identify nonzero singular values
        tolerance = (
            np.finfo(float).eps * max(X_centered.shape) * s[0]
        )

        nonzero = s > tolerance

        # Calculate reciprocal singular values
        s_inverse = np.zeros_like(s)
        s_inverse[nonzero] = 1.0 / s[nonzero]

        # Calculate regression coefficients
        weights = Vt.T @ (s_inverse * (U.T @ y_centered))

        # Calculate intercept
        bias = y_mean - X_mean @ weights

        # Store fitted attributes
        self.coef_ = weights
        self.intercept_ = float(bias)
        self.rank_ = int(np.sum(nonzero))
        self.n_features_in_ = X.shape[1]

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict numerical target values

        Parameters
        ----------
        X : ndarray
            Input feature matrix

        Returns
        -------
        ndarray
            Predicted target values
        """

        check_is_fitted(self, "coef_")

        X = np.asarray(X, dtype=float)

        # Validate inputs
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")

        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has an incorrect number of features")

        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        # Calculate predictions
        return X @ self.coef_ + self.intercept_