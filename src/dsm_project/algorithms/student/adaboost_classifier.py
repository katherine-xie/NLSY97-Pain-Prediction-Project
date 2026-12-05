from __future__ import annotations

import numpy as np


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
