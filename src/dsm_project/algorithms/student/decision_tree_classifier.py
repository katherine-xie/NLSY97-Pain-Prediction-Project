import numpy as np


def _gini_impurity(labels: np.ndarray) -> float:
    """Calculate Gini impurity for binary class labels.

    Parameters
    ----------
    labels : np.ndarray
        Array containing class labels (0 or 1).

    Returns
    -------
    float
        Gini impurity, between 0 and 0.5.
    """

    # An empty group has no impurity.
    if len(labels) == 0:
        return 0.0

    # Calculate the proportion of each class.
    proportion_one = np.mean(labels == 1)
    proportion_zero = 1 - proportion_one

    # Calculate Gini impurity.
    impurity = 1 - proportion_zero**2 - proportion_one**2

    return float(impurity)


def _best_split(X: np.ndarray, y: np.ndarray) -> tuple[int, float] | None:
    """Find the feature and threshold that give the best split."""

    num_samples, num_features = X.shape

    # Start with the impurity before splitting.
    best_impurity = _gini_impurity(y)
    best_feature = None
    best_threshold = None

    # Try each feature.
    for feature in range(num_features):

        # Find the unique values of this feature.
        values = np.unique(X[:, feature])

        # Try thresholds between consecutive values.
        for i in range(len(values) - 1):
            threshold = (values[i] + values[i + 1]) / 2

            # Divide observations into two groups.
            left_mask = X[:, feature] <= threshold

            left_labels = y[left_mask]
            right_labels = y[~left_mask]

            # Calculate impurity for each group.
            left_impurity = _gini_impurity(left_labels)
            right_impurity = _gini_impurity(right_labels)

            # Calculate weighted impurity.
            weighted_impurity = (
                len(left_labels) / num_samples * left_impurity
                + len(right_labels) / num_samples * right_impurity
            )

            # Remember the best split found so far.
            if weighted_impurity < best_impurity:
                best_impurity = weighted_impurity
                best_feature = feature
                best_threshold = threshold

    # Return None if no split improves impurity.
    if best_feature is None:
        return None

    return best_feature, float(best_threshold)
