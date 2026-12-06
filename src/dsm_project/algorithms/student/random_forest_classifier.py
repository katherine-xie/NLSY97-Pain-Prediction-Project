from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier as SklearnRandomForestClassifier

from dsm_project.algorithms.student.decision_tree_classifier import (
    DecisionTreeClassifier,
)


def _bootstrap_sample(
    X: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a bootstrap sample of the training data"""

    # Number of training observations
    num_samples = len(X)

    # Randomly select row indices with replacement
    indices = rng.integers(0, num_samples, size=num_samples)

    # Select the corresponding features and labels
    X_sample = X[indices]
    y_sample = y[indices]

    return X_sample, y_sample


class RandomForestClassifier(ClassifierMixin, BaseEstimator):
    """Binary random forest classifier using student-written trees.

    Parameters
    ----------
    n_estimators : int, default=10
        Number of decision trees to train.
    max_depth : int, default=3
        Maximum depth of each tree.
    min_samples_split : int, default=2
        Minimum number of observations required to split a node.
    max_features : int or None, default=None
        Number of features considered at each split.
        None means use the square root of the feature count.
    random_state : int or None, default=None
        Random seed for reproducibility.
    """

    def __init__(
        self,
        n_estimators: int = 10,
        max_depth: int = 3,
        min_samples_split: int = 2,
        max_features: int | None = None,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> RandomForestClassifier:
        """Train multiple decision trees on bootstrap samples."""

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        # Validate the training data.
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a nonempty 2D array")

        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must contain one label per training row")

        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        if not np.isin(y, [0, 1]).all():
            raise ValueError("y must contain only 0 or 1")

        # Validate the number of trees.
        if type(self.n_estimators) is not int or self.n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer")

        # Validate the random seed.
        if self.random_state is not None and (
            type(self.random_state) is not int 
            or self.random_state < 0
        ):
            raise ValueError("random_state must be a nonnegative integer")

        # Default: consider sqrt(number of features) per split.
        if self.max_features is None:
            max_features = max(1, int(np.sqrt(X.shape[1])))
        else:
            max_features = self.max_features

        if (
            type(max_features) is not int
            or not 1 <= max_features <= X.shape[1]
        ):
            raise ValueError("max_features must be between 1 and n_features")

        # Create a reproducible random number generator.
        rng = np.random.default_rng(self.random_state)

        # Store the trained decision trees.
        self.estimators_ = []

        for _ in range(self.n_estimators):

            # Create a different bootstrap sample for each tree.
            X_sample, y_sample = _bootstrap_sample(X, y, rng)

            # Generate a random seed for this tree.
            tree_seed = int(rng.integers(0, 2**32 - 1))

            # Create and train a decision tree.
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=max_features,
                random_state=tree_seed,
            )

            tree.fit(X_sample, y_sample)

            # Save the trained tree.
            self.estimators_.append(tree)

        self.n_features_in_ = X.shape[1]
        self.classes_ = np.array([0, 1])
        self.max_features_ = max_features

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Average class probabilities from all trees."""

        # Check that the forest has been trained.
        if not hasattr(self, "estimators_"):
            raise RuntimeError("Fit the forest before predicting")

        X = np.asarray(X, dtype=float)

        # Validate the prediction data.
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("X has the wrong number of features")

        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        # Collect predictions from every tree.
        probabilities = []

        for tree in self.estimators_:
            probabilities.append(tree.predict_proba(X))

        # Average probabilities across all trees.
        return np.mean(probabilities, axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict binary class labels using averaged probabilities."""

        probabilities = self.predict_proba(X)

        # Predict class 1 when its probability exceeds 0.5.
        return (probabilities[:, 1] > 0.5).astype(int)


def test_invalid_inputs():
    """Check that the forest rejects invalid inputs."""

    X = np.array([
        [0, 0],
        [1, 1],
        [2, 0],
        [3, 1],
    ])
    y = np.array([0, 0, 1, 1])

    # Number of trees must be positive.
    with pytest.raises(ValueError):
        RandomForestClassifier(n_estimators=0).fit(X, y)

    # Cannot select more features than exist.
    with pytest.raises(ValueError):
        RandomForestClassifier(max_features=3).fit(X, y)

    # Random seed cannot be negative.
    with pytest.raises(ValueError):
        RandomForestClassifier(random_state=-1).fit(X, y)

    # Only binary labels are supported.
    with pytest.raises(ValueError):
        RandomForestClassifier().fit(X, [0, 1, 2, 3])

    # Prediction before fitting should raise an error.
    with pytest.raises(RuntimeError):
        RandomForestClassifier().predict(X)

    # Prediction data must have the correct number of features.
    model = RandomForestClassifier().fit(X, y)

    with pytest.raises(ValueError):
        model.predict([[1, 2, 3]])


def test_against_sklearn():
    """Compare my random forest with scikit-learn."""

    # Create a simple dataset with two clearly separated classes.
    X = np.array([[0.0]] * 30 + [[1.0]] * 30)
    y = np.array([0] * 30 + [1] * 30)

    X_test = np.array([[0.0], [1.0]])

    # My implementation
    my_model = RandomForestClassifier(
        n_estimators=9,
        max_depth=2,
        random_state=42,
    ).fit(X, y)

    # Scikit-learn implementation
    reference = SklearnRandomForestClassifier(
        n_estimators=9,
        max_depth=2,
        random_state=42,
    ).fit(X, y)

    # Both models should correctly classify the observations.
    np.testing.assert_array_equal(
        my_model.predict(X_test),
        [0, 1],
    )

    np.testing.assert_array_equal(
        my_model.predict(X_test),
        reference.predict(X_test),
    )
