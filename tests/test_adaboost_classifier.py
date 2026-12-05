import numpy as np

from dsm_project.algorithms.student.adaboost_classifier import (
    _stump_predict,
    _weighted_error,
)


def test_stump_predictions():
    """Check predictions from a single decision stump."""

    X = np.array([[0.0], [1.0], [2.0], [3.0]])

    predictions = _stump_predict(
        X,
        feature=0,
        threshold=1.5,
    )

    np.testing.assert_array_equal(
        predictions,
        [0, 0, 1, 1],
    )

    # Reversing the rule should reverse the predictions.
    reversed_predictions = _stump_predict(
        X,
        feature=0,
        threshold=1.5,
        polarity=-1,
    )

    np.testing.assert_array_equal(
        reversed_predictions,
        [1, 1, 0, 0],
    )


def test_weighted_error():
    """Check weighted classification error."""

    y = np.array([0, 0, 1, 0])
    predictions = np.array([0, 0, 1, 1])

    weights = np.array([0.1, 0.2, 0.3, 0.4])

    error = _weighted_error(y, predictions, weights)

    # Only the last observation is incorrect.
    assert np.isclose(error, 0.4)
