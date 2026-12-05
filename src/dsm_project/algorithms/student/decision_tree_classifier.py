from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def _gini_impurity(labels: np.ndarray) -> float:
    """
    Calculate Gini impurity for binary class labels

    Parameters
    ----------
    labels : np.ndarray
        Array containing class labels (0 or 1)

    Returns
    -------
    float
        Gini impurity, between 0 and 0.5
    """

    # An empty group has no impurity
    if len(labels) == 0:
        return 0.0

    # Calculate the proportion of each class
    proportion_one = np.mean(labels == 1)
    proportion_zero = 1 - proportion_one

    # Calculate Gini impurity
    impurity = 1 - proportion_zero**2 - proportion_one**2

    return float(impurity)


def _best_split(
    X: np.ndarray,
    y: np.ndarray,
    max_features: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[int, float] | None:

    """Find the feature and threshold that give the best split"""

    num_samples, num_features = X.shape

    # Start with the impurity before splitting
    best_impurity = _gini_impurity(y)
    best_feature = None
    best_threshold = None

    # Determine which features to consider.
    if max_features is None:
        # Regular decision tree: consider all features.
        feature_indices = range(num_features)

    else:
        # Random forest: consider a random subset.
        if not 1 <= max_features <= num_features:
            raise ValueError("max_features must be between 1 and num_features")

        if rng is None:
            raise ValueError("rng is required for random feature selection")

        feature_indices = rng.choice(
            num_features,
            size=max_features,
            replace=False,
        )

    # Try each feature
    for feature in feature_indices:

        # Find the unique values of this feature
        values = np.unique(X[:, feature])

        # Try thresholds between consecutive values
        for i in range(len(values) - 1):
            threshold = (values[i] + values[i + 1]) / 2

            # Divide observations into two groups
            left_mask = X[:, feature] <= threshold

            left_labels = y[left_mask]
            right_labels = y[~left_mask]

            # Calculate impurity for each group
            left_impurity = _gini_impurity(left_labels)
            right_impurity = _gini_impurity(right_labels)

            # Calculate weighted impurity
            weighted_impurity = (
                len(left_labels) / num_samples * left_impurity
                + len(right_labels) / num_samples * right_impurity
            )

            # Remember the best split found so far
            if weighted_impurity < best_impurity:
                best_impurity = weighted_impurity
                best_feature = feature
                best_threshold = threshold

    # Return None if no split improves impurity
    if best_feature is None:
        return None

    return best_feature, float(best_threshold)


def _build_tree(
    X: np.ndarray,
    y: np.ndarray,
    depth: int = 0,
    max_depth: int = 3,
    min_samples_split: int = 2,
    max_features: int | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    
    """Build a decision tree using recursive binary splitting"""

    # Find the majority class in this group
    # If classes are tied, predict class 0
    prediction = int(np.mean(y) > 0.5)

    # Store the prediction and proportion of class 1
    leaf = {
        "prediction": prediction,
        "probability_one": float(np.mean(y)),
    }

    # Stop if stopping condition reached
    if (
        depth >= max_depth
        or len(y) < min_samples_split
        or _gini_impurity(y) == 0
    ):
        return leaf

    # Find the best split for this group
    split = _best_split(
        X,
        y,
        max_features=max_features,
        rng=rng,
    )

    # Stop if no split improves impurity
    if split is None:
        return leaf

    feature, threshold = split

    # Divide observations into left and right groups
    left_mask = X[:, feature] <= threshold
    right_mask = ~left_mask

    # Build both branches using recursion
    left_tree = _build_tree(
        X[left_mask],
        y[left_mask],
        depth=depth + 1,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        max_features=max_features,
        rng=rng,
    )

    right_tree = _build_tree(
        X[right_mask],
        y[right_mask],
        depth=depth + 1,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        max_features=max_features,
        rng=rng,
    )


    # Return the completed decision node
    return {
        "feature": feature,
        "threshold": threshold,
        "left": left_tree,
        "right": right_tree,
    }


class DecisionTreeClassifier(ClassifierMixin, BaseEstimator):
    """
    Binary decision tree classifier using Gini impurity

    Parameters
    ----------
    max_depth : int, default=3
        Maximum depth of the decision tree
    min_samples_split : int, default=2
        Minimum number of observations needed to split a node
    """

    def __init__(
        self,
        max_depth: int = 3,
        min_samples_split: int = 2,
        max_features: int | None = None,
        random_state: int | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeClassifier:
        """Build a decision tree from training data"""

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        # Check the model settings
        if type(self.max_depth) is not int or self.max_depth < 1:
            raise ValueError("max_depth must be a positive integer")

        if type(self.min_samples_split) is not int or self.min_samples_split < 2:
            raise ValueError("min_samples_split must be an integer >= 2")

        # Check the training data
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a nonempty 2D array")

        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("X and y must have the same number of rows")

        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        if not np.isin(y, [0, 1]).all():
            raise ValueError("y must contain only 0 or 1")

        # Validate random feature selection settings.
        if self.max_features is not None:
            if (
                type(self.max_features) is not int
                or not 1 <= self.max_features <= X.shape[1]
            ):
                raise ValueError(
                    "max_features must be between 1 and the number of features"
                )

        if self.random_state is not None:
            if type(self.random_state) is not int or self.random_state < 0:
                raise ValueError("random_state must be a nonnegative integer")

        # Create the random number generator.
        rng = np.random.default_rng(self.random_state)


        # Build and store the decision tree
        self.tree_ = _build_tree(
            X,
            y,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            max_features=self.max_features,
            rng=rng,
        )


        self.n_features_in_ = X.shape[1]
        self.classes_ = np.array([0, 1])

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels for new observations"""

        if not hasattr(self, "tree_"):
            raise RuntimeError("Fit the model before predicting")

        X = np.asarray(X, dtype=float)

        # Check the prediction data
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("X has the wrong number of features")

        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        # Predict each observation using the tree
        predictions = []

        for row in X:
            prediction = self._predict_one(row, self.tree_)
            predictions.append(prediction)

        return np.array(predictions, dtype=int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities for new observations"""

        if not hasattr(self, "tree_"):
            raise RuntimeError("Fit the model before predicting")

        X = np.asarray(X, dtype=float)

        # Check the prediction data
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("X has the wrong number of features")

        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        probabilities = np.empty((len(X), 2), dtype=float)

        # Predict probabilities for each observation
        for i, row in enumerate(X):
            node = self.tree_

            # Follow the tree until we reach a leaf
            while "feature" in node:
                if row[node["feature"]] <= node["threshold"]:
                    node = node["left"]
                else:
                    node = node["right"]

            # Get the proportion of class 1 at this leaf
            probability_one = node["probability_one"]

            probabilities[i] = [1 - probability_one, probability_one]

        return probabilities

    @staticmethod
    def _predict_one(row: np.ndarray, node: dict[str, Any]) -> int:
        """Follow the tree to predict one observation"""

        # Follow the branches until we reach a leaf
        while "feature" in node:

            feature = node["feature"]
            threshold = node["threshold"]

            node = node["left"] if row[feature] <= threshold else node["right"]

        # Return the prediction stored at the leaf
        return int(node["prediction"])
