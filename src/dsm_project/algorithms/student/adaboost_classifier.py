from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def _stump_predict(
    X: np.ndarray,
    feature: int,
    threshold: float,
    polarity: int = 1,
) -> np.ndarray:
    """Predict binary labels using a single decision stump."""

    # Classify observations based on one feature.
    predictions = (X[:, feature] > threshold).astype(int)

    # Allow the stump to reverse the classification rule.
    if polarity == -1:
        predictions = 1 - predictions

    return predictions


def _weighted_error(
    y: np.ndarray,
    predictions: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Calculate the weighted proportion of incorrect predictions."""

    # Identify incorrectly classified observations.
    incorrect = y != predictions

    # Sum their weights and divide by the total weight.
    return float(
        np.sum(weights[incorrect]) / np.sum(weights)
    )


def _best_stump(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
) -> tuple[int, float, int, float]:
    """Find the decision stump with the lowest weighted error."""

    best_error = float("inf")
    best_stump = None

    # Try each input feature.
    for feature in range(X.shape[1]):

        # Sort observations by this feature.
        order = np.argsort(X[:, feature])
        values = X[order, feature]
        labels = y[order]
        sorted_weights = weights[order]

        # Cumulative weights for each class.
        positive = np.r_[
            0.0,
            np.cumsum(sorted_weights * (labels == 1)),
        ]
        negative = np.r_[
            0.0,
            np.cumsum(sorted_weights * (labels == 0)),
        ]

        # Candidate splits occur between distinct feature values.
        cuts = np.r_[
            0,
            np.flatnonzero(values[:-1] != values[1:]) + 1,
            len(values),
        ]

        for cut in cuts:

            # Normal rule: predict 0 on left, 1 on right.
            normal_error = (
                positive[cut]
                + negative[-1]
                - negative[cut]
            )

            # Reversed rule: predict 1 on left, 0 on right.
            reverse_error = (
                negative[cut]
                + positive[-1]
                - positive[cut]
            )

            # Determine the threshold.
            if cut == 0:
                threshold = -np.inf
            elif cut == len(values):
                threshold = np.inf
            else:
                threshold = float(
                    values[cut - 1] / 2 + values[cut] / 2
                )

            # Compare both classification directions.
            for polarity, error in (
                (1, normal_error),
                (-1, reverse_error),
            ):
                error = float(
                    np.clip(error / weights.sum(), 0, 1)
                )

                if error < best_error - 1e-12:
                    best_error = error
                    best_stump = (
                        feature,
                        threshold,
                        polarity,
                        error,
                    )

    return best_stump


def _stump_weight(error: float) -> float:
    """Calculate the voting weight of a decision stump."""

    # Avoid division by zero when error is exactly 0 or 1.
    error = np.clip(error, 1e-12, 1 - 1e-12)

    return float(0.5 * np.log((1 - error) / error))


def _update_weights(
    y: np.ndarray,
    predictions: np.ndarray,
    weights: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Increase weights for misclassified observations."""

    # Correct predictions get smaller weights.
    # Incorrect predictions get larger weights.
    adjustments = np.where(
        y == predictions,
        -alpha,
        alpha,
    )

    updated_weights = weights * np.exp(adjustments)

    # Normalize so all weights sum to 1.
    return updated_weights / updated_weights.sum()


class AdaBoostClassifier(ClassifierMixin, BaseEstimator):
    """Binary AdaBoost classifier using weighted decision stumps."""

    def __init__(self, n_estimators: int = 50) -> None:
        self.n_estimators = n_estimators

    def fit(self, X: np.ndarray, y: np.ndarray) -> AdaBoostClassifier:
        """Train decision stumps with adaptive observation weights."""

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        # Validate inputs.
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a nonempty 2D array")

        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must have one label per row")

        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        if not np.isin(y, [0, 1]).all():
            raise ValueError("y must contain only 0 or 1")

        if type(self.n_estimators) is not int or self.n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer")

        # Give all observations equal initial weights.
        weights = np.full(len(X), 1 / len(X))

        self.estimators_ = []
        self.estimator_weights_ = []
        self.estimator_errors_ = []

        for _ in range(self.n_estimators):

            # Step 1: Find the best weighted decision stump.
            feature, threshold, polarity, error = _best_stump(
                X, y, weights
            )

            # Stop if the stump is no better than chance.
            if error >= 0.5 - 1e-12:
                break

            # Step 2: Get the stump predictions.
            predictions = _stump_predict(
                X, feature, threshold, polarity
            )

            # Step 3: Calculate the stump's voting weight.
            alpha = _stump_weight(error)

            # Step 4: Store the stump and its weight.
            self.estimators_.append(
                (feature, threshold, polarity)
            )
            self.estimator_weights_.append(alpha)
            self.estimator_errors_.append(error)

            # Stop early if the stump is perfect.
            if error <= 1e-12:
                break

            # Step 5: Update observation weights.
            weights = _update_weights(
                y, predictions, weights, alpha
            )

        self.n_features_in_ = X.shape[1]
        self.classes_ = np.array([0, 1])

        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Calculate weighted voting scores."""

        if not hasattr(self, "estimators_"):
            raise RuntimeError("Fit the model before predicting")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("X has the wrong number of features")

        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        scores = np.zeros(len(X))

        # Each stump contributes its weighted vote.
        for (feature, threshold, polarity), alpha in zip(
            self.estimators_,
            self.estimator_weights_,
            strict=True,
        ):
            predictions = _stump_predict(
                X, feature, threshold, polarity
            )

            # Convert labels 0/1 into votes -1/+1.
            votes = 2 * predictions - 1
            scores += alpha * votes

        return scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict binary class labels using weighted voting."""

        scores = self.decision_function(X)

        return (scores > 0).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Convert weighted voting scores into probabilities."""

        scores = self.decision_function(X)

        # Prevent exponential overflow.
        scores = np.clip(scores, -350, 350)

        probability_one = 1 / (1 + np.exp(-2 * scores))

        return np.column_stack(
            [1 - probability_one, probability_one]
        )
