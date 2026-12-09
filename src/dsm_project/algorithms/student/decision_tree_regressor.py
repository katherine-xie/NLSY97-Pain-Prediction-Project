from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin


def _mse(y: np.ndarray) -> float:
    """Calculate mean squared deviation from target mean"""

    return float(np.mean((y - y.mean()) ** 2))


def _best_split(
    X: np.ndarray,
    y: np.ndarray,
) -> tuple[int, float] | None:
    """Find the feature and threshold that most reduce weighted MSE"""

    best_error = _mse(y)
    best_split = None

    # Consider every feature
    for feature in range(X.shape[1]):
        values = np.unique(X[:, feature])

        # Try thresholds between consecutive distinct values
        for lower, upper in zip(
            values[:-1], values[1:], strict=True
        ):
            threshold = float(lower / 2 + upper / 2)

            # Guard against floating-point rounding
            if threshold >= upper:
                threshold = float(lower)

            # Divide observations into two groups
            left = X[:, feature] <= threshold
            right = ~left

            # Calculate weighted MSE
            error = (
                left.sum() * _mse(y[left])
                + right.sum() * _mse(y[right])
            ) / len(y)

            # Remember the best split
            if error < best_error:
                best_error = error
                best_split = (feature, threshold)

    return best_split


def _build_tree(
    X: np.ndarray,
    y: np.ndarray,
    depth: int = 0,
    max_depth: int = 3,
    min_samples_split: int = 2,
) -> dict[str, Any]:
    """Build a regression tree recursively"""

    # Predict the mean target value at a leaf
    leaf = {"prediction": float(y.mean())}

    # Check stopping conditions
    if (
        depth >= max_depth
        or len(y) < min_samples_split
        or _mse(y) == 0
    ):
        return leaf

    # Find the best split
    split = _best_split(X, y)

    # Stop if no split improves impurity
    if split is None:
        return leaf

    feature, threshold = split

    # Divide observations into two groups
    left = X[:, feature] <= threshold

    # Recursively construct both branches
    return {
        "feature": feature,
        "threshold": threshold,
        "left": _build_tree(
            X[left],
            y[left],
            depth + 1,
            max_depth,
            min_samples_split,
        ),
        "right": _build_tree(
            X[~left],
            y[~left],
            depth + 1,
            max_depth,
            min_samples_split,
        ),
    }


class DecisionTreeRegressor(RegressorMixin, BaseEstimator):
    """
    Decision tree regressor using mean squared error

    Parameters
    ----------
    max_depth : int, default=3
        Maximum depth of the tree
    min_samples_split : int, default=2
        Minimum number of observations required to split a node

    Attributes
    ----------
    tree_ : dict
        Fitted decision tree
    n_features_in_ : int
        Number of features observed during training
    """

    def __init__(
        self,
        max_depth: int = 3,
        min_samples_split: int = 2,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
    ) -> DecisionTreeRegressor:
        """
        Build a regression tree from training data

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features
        y : array-like of shape (n_samples,)
            Numerical target values

        Returns
        -------
        DecisionTreeRegressor
            Fitted model
        """

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        # Validate model settings
        if type(self.max_depth) is not int or self.max_depth < 1:
            raise ValueError("max_depth must be a positive integer")

        if (
            type(self.min_samples_split) is not int
            or self.min_samples_split < 2
        ):
            raise ValueError("min_samples_split must be an integer >= 2")

        # Validate training data
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a nonempty 2D array")

        if y.shape != (len(X),):
            raise ValueError("X and y must have the same number of rows")

        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X and y must contain only finite values")

        # Build and store the fitted tree
        self.tree_ = _build_tree(
            X,
            y,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
        )

        self.n_features_in_ = X.shape[1]

        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """
        Predict numerical target values

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted numerical target values
        """

        if not hasattr(self, "tree_"):
            raise RuntimeError("Fit the model before predicting")

        X = np.asarray(X, dtype=float)

        # Validate prediction data
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("X has the wrong number of features")

        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        # Predict each observation
        return np.array(
            [self._predict_one(row, self.tree_) for row in X],
            dtype=float,
        )

    @staticmethod
    def _predict_one(
        row: np.ndarray,
        node: dict[str, Any],
    ) -> float:
        """Follow decision nodes until reaching a leaf"""

        while "feature" in node:
            if row[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]

        return float(node["prediction"])