import numpy as np
import pytest
from sklearn.ensemble import AdaBoostClassifier as SklearnAdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier as SklearnDecisionTreeClassifier

from dsm_project.algorithms.student.adaboost_classifier import (
    AdaBoostClassifier,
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


def test_adaboost_training():
    """Check that multiple stumps learn a simple dataset."""

    X = np.arange(7, dtype=float).reshape(-1, 1)
    y = np.array([0, 0, 1, 0, 1, 1, 1])

    model = AdaBoostClassifier(n_estimators=20).fit(X, y)

    # The dataset requires more than one useful stump.
    assert len(model.estimators_) > 1
    assert len(model.estimators_) <= 20

    # Verify the ensemble predictions.
    np.testing.assert_array_equal(model.predict(X), y)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (7, 2)

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(7),
    )

    assert len(model.estimators_) == len(model.estimator_weights_)


def test_adaboost_validation():
    """Check reproducibility and input validation."""

    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])

    model1 = AdaBoostClassifier(n_estimators=10).fit(X, y)
    model2 = AdaBoostClassifier(n_estimators=10).fit(X, y)

    np.testing.assert_array_equal(
        model1.predict(X),
        model2.predict(X),
    )

    with pytest.raises(RuntimeError):
        AdaBoostClassifier().predict(X)

    with pytest.raises(ValueError):
        AdaBoostClassifier(n_estimators=0).fit(X, y)

    with pytest.raises(ValueError):
        AdaBoostClassifier().fit(X, np.array([0, 0, 1, 2]))

    with pytest.raises(ValueError):
        model1.predict(np.array([[1.0, 2.0]]))


def test_adaboost_against_sklearn():
    """Compare predictions with scikit-learn AdaBoost."""

    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])

    student = AdaBoostClassifier(n_estimators=10).fit(X, y)

    reference = SklearnAdaBoostClassifier(
        estimator=SklearnDecisionTreeClassifier(
            max_depth=1,
            random_state=42,
        ),
        n_estimators=10,
        random_state=42,
    ).fit(X, y)

    np.testing.assert_array_equal(student.predict(X), y)

    np.testing.assert_array_equal(
        student.predict(X),
        reference.predict(X),
    )
