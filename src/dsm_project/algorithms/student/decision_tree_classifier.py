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
