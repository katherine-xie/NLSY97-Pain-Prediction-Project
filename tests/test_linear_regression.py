import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression as SklearnLinearRegression

from dsm_project.algorithms.student.linear_regression import LinearRegression


def test_linear_regression_coefficients():
    """The model tests a known linear relationship"""

    X = np.array([[1], [2], [3], [4]])
    y = np.array([3, 5, 7, 9])

    model = LinearRegression().fit(X, y)

    np.testing.assert_allclose(model.coef_, [2.0])
    assert model.intercept_ == pytest.approx(1.0)

def test_linear_regression_predictions():
    """Predictions should have the correct values and shape"""

    X = np.array([[1], [2], [3], [4]])
    y = np.array([3, 5, 7, 9])

    model = LinearRegression().fit(X, y)

    predictions = model.predict(np.array([[5], [6]]))

    assert predictions.shape == (2,)
    np.testing.assert_allclose(predictions, [11, 13])

def test_linear_regression_rank_deficiency():
    """The model should handle linearly dependent features."""

    X = np.array([
        [1, 2],
        [2, 4],
        [3, 6],
        [4, 8],
    ])

    y = np.array([3, 5, 7, 9])

    model = LinearRegression().fit(X, y)

    assert model.rank_ == 1

    np.testing.assert_allclose(
        model.predict(X),
        y,
        atol=1e-10,
    )

def test_linear_regression_matches_sklearn():
    """Test my implementation against sklearn's LinearRegression"""

    rng = np.random.default_rng(42)

    X = rng.normal(size=(100, 3))
    y = X @ np.array([2.0, -1.0, 3.0]) + 0.5
    y += rng.normal(scale=0.1, size=100)

    model = LinearRegression().fit(X, y)
    reference = SklearnLinearRegression().fit(X, y)

    np.testing.assert_allclose(
        model.coef_,
        reference.coef_,
        atol=1e-10,
    )

    assert model.intercept_ == pytest.approx(
        reference.intercept_
    )

    np.testing.assert_allclose(
        model.predict(X),
        reference.predict(X),
        atol=1e-10,
    )

@pytest.mark.parametrize(
    "X, y",
    [
        ([[1], [2]], [1]),
        ([1, 2], [1, 2]),
        ([[1], [np.nan]], [1, 2]),
        ([[1], [2]], [1, np.inf]),
        (np.empty((0, 1)), []),
    ],
)

def test_linear_regression_invalid_input(X, y):
    """Invalid training data should be regected"""

    with pytest.raises(ValueError):
        LinearRegression().fit(X, y)

def test_linear_regression_unfitted_model():
    """Prediction before fitting should raise an error"""

    model = LinearRegression()

    with pytest.raises(NotFittedError):
        model.predict([[1.0]])

def test_linear_regression_invalid_prediction():
    """Prediction should require the same number of features"""

    model = LinearRegression().fit(
        [[1], [2]],
        [3, 5],
    )

    with pytest.raises(ValueError):
        model.predict([[1, 2]])