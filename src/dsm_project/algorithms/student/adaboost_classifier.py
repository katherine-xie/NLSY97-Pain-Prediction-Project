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
