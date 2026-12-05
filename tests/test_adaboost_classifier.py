import numpy as np

from dsm_project.algorithms.student.adaboost_classifier import (
    _best_stump,
    _stump_predict,
    _stump_weight,
    _update_weights,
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


def test_best_stump():
    """Check that the stump minimizes weighted error."""

    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 1, 0, 1])

    weights = np.array([0.15, 0.05, 0.65, 0.15])

    feature, threshold, polarity, error = _best_stump(
        X, y, weights
    )

    assert feature == 0
    assert np.isclose(threshold, 2.5)
    assert polarity == 1
    assert np.isclose(error, 0.05)



def test_weight_update():
    """Check that mistakes receive more weight."""

    y = np.array([0, 0, 1, 1])
    predictions = np.array([0, 1, 1, 1])

    weights = np.full(4, 0.25)

    alpha = _stump_weight(0.25)

    updated = _update_weights(
        y, predictions, weights, alpha
    )

    # The second observation was misclassified.
    expected = np.array([1 / 6, 0.5, 1 / 6, 1 / 6])

    np.testing.assert_allclose(updated, expected)
    assert np.isclose(updated.sum(), 1)
