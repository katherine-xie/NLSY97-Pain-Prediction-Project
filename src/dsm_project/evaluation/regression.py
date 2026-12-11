"""Evaluation metrics for regression models"""

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def evaluate_regression(
    y_true: ArrayLike,
    y_pred: ArrayLike,
) -> dict[str, float]:
    """
    Calculate regression evaluation metrics

    Parameters
    ----------
    y_true : array-like
        Observed target values
    y_pred : array-like
        Predicted target values

    Returns
    -------
    dict
        MAE, RMSE, and R² scores
    """
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R²": float(r2_score(y_true, y_pred)),
    }