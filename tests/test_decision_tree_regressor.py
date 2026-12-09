import numpy as np
import pytest
from sklearn.tree import DecisionTreeRegressor as ReferenceDecisionTree

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.decision_tree_regressor import (
    DecisionTreeRegressor,
    _best_split,
    _mse,
)


def test_mse_and_best_split():
    """Verify impurity and split selection mathematically"""

    X = np.array([[0], [1], [2], [3]])
    y = np.array([1, 3, 9, 11])

    assert _mse(y) == pytest.approx(17)
    assert _best_split(X, y) == (0, 1.5)


def test_leaf_means_and_reference():
    """Compare leaf predictions with scikit-learn"""

    X = np.array([[0], [1], [2], [3]])
    y = np.array([1, 3, 9, 11])

    model = DecisionTreeRegressor(max_depth=1).fit(X, y)

    reference = ReferenceDecisionTree(
        max_depth=1,
        random_state=42,
    ).fit(X, y)

    X_test = [[0.5], [1.5], [2.5]]

    np.testing.assert_allclose(
        model.predict(X_test),
        [2, 2, 10],
    )

    np.testing.assert_allclose(
        model.predict(X_test),
        reference.predict(X_test),
    )


def test_stopping_conditions():
    """Verify when the tree should stop splitting"""

    X = [[0], [1], [2], [3]]
    y = [1, 3, 9, 11]

    # Too few observations to split
    model = DecisionTreeRegressor(
        min_samples_split=5
    ).fit(X, y)

    np.testing.assert_allclose(
        model.predict(X),
        [6] * 4,
    )

    # No distinct feature values to split
    model = DecisionTreeRegressor().fit(
        [[0], [0]],
        [2, 4],
    )

    np.testing.assert_allclose(
        model.predict([[0], [1]]),
        [3, 3],
    )

    # Targets already have zero impurity
    model = DecisionTreeRegressor().fit(X, [7] * 4)

    np.testing.assert_allclose(
        model.predict(X),
        [7] * 4,
    )


def test_recursive_splitting_and_determinism():
    """Verify recursive splitting and reproducibility"""

    X = [[0], [1], [2], [3]]
    y = [1, 3, 9, 11]

    model = DecisionTreeRegressor(max_depth=2).fit(X, y)
    other = DecisionTreeRegressor(max_depth=2).fit(X, y)

    assert model.tree_ == other.tree_

    np.testing.assert_allclose(model.predict(X), y)


def test_registry_and_output_shape():
    """Verify registration and prediction shapes"""

    model = create_student_algorithm(
        "decision_tree_regressor"
    ).fit([[0], [1]], [2, 5])

    assert isinstance(model, DecisionTreeRegressor)
    assert model.predict([[0]]).shape == (1,)
    assert model.predict(np.empty((0, 1))).shape == (0,)


@pytest.mark.parametrize(
    "X, y",
    [
        ([], []),
        ([[1]], [1, 2]),
        ([[np.nan]], [1]),
        ([[1]], [np.inf]),
    ],
)
def test_invalid_training_data(X, y):
    """Reject invalid training data"""

    with pytest.raises(ValueError):
        DecisionTreeRegressor().fit(X, y)


def test_invalid_parameters_and_predictions():
    """Reject invalid settings and prediction inputs"""

    with pytest.raises(ValueError):
        DecisionTreeRegressor(max_depth=0).fit(
            [[0], [1]], [1, 2]
        )

    with pytest.raises(ValueError):
        DecisionTreeRegressor(min_samples_split=1).fit(
            [[0], [1]], [1, 2]
        )

    with pytest.raises(RuntimeError):
        DecisionTreeRegressor().predict([[1]])

    model = DecisionTreeRegressor().fit(
        [[0], [1]], [1, 2]
    )

    with pytest.raises(ValueError):
        model.predict([[1, 2]])

    with pytest.raises(ValueError):
        model.predict([[np.nan]])