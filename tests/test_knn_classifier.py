import numpy as np
import pytest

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
    """Check that predicting before training raises an error."""

    model = KNNClassifier(n_neighbors=3)

    # The model should raise error if fit() wasn't called
    with pytest.raises(RuntimeError):
        model.predict([[1]])
