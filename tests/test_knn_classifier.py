import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

from dsm_project.algorithms.student.knn_classifier import KNNClassifier


def test_knn_predictions():
    """Check that my KNN correctly classifies observations"""

    # Create  small training dataset
    X_train = np.array([[0], [1], [3], [4]])
    y_train = np.array([0, 0, 1, 1])

    # Train KNN using the 3 nearest neighbors
    model = KNNClassifier(n_neighbors=3)
    model.fit(X_train, y_train)

    # Make predictions for two new observations
    X_test = np.array([[0.2], [3.8]])
    predictions = model.predict(X_test)

    # Check that the predictions are correct
    np.testing.assert_array_equal(predictions, [0, 1])


def test_predict_before_fit():
    """Check that predicting before training raises error"""

    model = KNNClassifier(n_neighbors=3)

    # The model should raise error if fit() wasn't called
    with pytest.raises(RuntimeError):
        model.predict([[1]])


def test_predict_probabilities():
    """Check that KNN calculates class probabilities correctly"""

    X_train = np.array([[0], [1], [3], [4]])
    y_train = np.array([0, 0, 1, 1])

    model = KNNClassifier(n_neighbors=3)
    model.fit(X_train, y_train)

    probabilities = model.predict_proba([[0.2]])

    # Two neighbors are class 0 and one is class 1
    expected = [[2 / 3, 1 / 3]]

    np.testing.assert_allclose(probabilities, expected)


def test_invalid_inputs():
    """Check that KNN rejects invalid inputs"""

    X_train = np.array([[0], [1], [3], [4]])
    y_train = np.array([0, 0, 1, 1])

    # k cannot be zero.
    with pytest.raises(ValueError):
        KNNClassifier(n_neighbors=0).fit(X_train, y_train)

    # k cannot exceed  num. of training observations
    with pytest.raises(ValueError):
        KNNClassifier(n_neighbors=5).fit(X_train, y_train)

    # Classes must be 0 or 1
    with pytest.raises(ValueError):
        KNNClassifier(n_neighbors=3).fit(X_train, [0, 0, 1, 2])

    # Prediction data must have the correct num. of features
    model = KNNClassifier(n_neighbors=3).fit(X_train, y_train)

    with pytest.raises(ValueError):
        model.predict([[1, 2]])


def test_against_sklearn():
    """Compare my KNN predictions with scikit-learn"""

    # Create a small dataset
    X_train = np.array(
        [
            [0, 0],
            [0, 1],
            [3, 3],
            [4, 4],
        ]
    )

    y_train = np.array([0, 0, 1, 1])

    X_test = np.array(
        [
            [0.1, 0.2],
            [3.5, 3.4],
        ]
    )

    # Train my implementation
    my_model = KNNClassifier(n_neighbors=3)
    my_model.fit(X_train, y_train)

    # Train sklearn's model
    sklearn_model = KNeighborsClassifier(n_neighbors=3)
    sklearn_model.fit(X_train, y_train)

    # Compare predicted labels
    np.testing.assert_array_equal(
        my_model.predict(X_test),
        sklearn_model.predict(X_test),
    )

    # Compare predicted class probabilities
    np.testing.assert_allclose(
        my_model.predict_proba(X_test),
        sklearn_model.predict_proba(X_test),
    )
