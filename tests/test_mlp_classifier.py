import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier as SklearnMLPClassifier

from dsm_project.algorithms.student.mlp_classifier import (
    MLPClassifier,
    _backward,
    _binary_cross_entropy,
    _forward,
    _relu,
    _sigmoid,
)


def test_activation_functions():
    """Check ReLU and sigmoid calculations."""

    # ReLU should replace negative values with zero.
    values = np.array([-2.0, 0.0, 3.0])

    np.testing.assert_allclose(
        _relu(values),
        [0.0, 0.0, 3.0],
    )

    # Sigmoid of zero should equal 0.5.
    assert np.isclose(_sigmoid(np.array([0.0]))[0], 0.5)

    # Sigmoid should approach 0 and 1 for extreme inputs.
    probabilities = _sigmoid(np.array([-100.0, 100.0]))

    np.testing.assert_allclose(
        probabilities,
        [0.0, 1.0],
        atol=1e-10,
    )


def test_forward_propagation():
    """Check forward propagation with known weights."""

    # Two observations, each with two features.
    X = np.array(
        [
            [2.0, 1.0],
            [0.0, 3.0],
        ]
    )

    # Weights and biases for the hidden layer.
    W1 = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ]
    )
    b1 = np.array([0.0, 0.0])

    # Weights and biases for the output layer.
    W2 = np.array(
        [
            [1.0],
            [-1.0],
        ]
    )
    b2 = np.array([0.0])

    # Perform forward propagation.
    hidden, probabilities = _forward(X, W1, b1, W2, b2)

    # Check hidden-layer calculations.
    expected_hidden = np.array(
        [
            [2.0, 1.0],
            [0.0, 3.0],
        ]
    )

    np.testing.assert_allclose(hidden, expected_hidden)

    # Check the output probabilities.
    expected_probabilities = np.array(
        [
            [0.73105858],
            [0.04742587],
        ]
    )

    np.testing.assert_allclose(
        probabilities,
        expected_probabilities,
        atol=1e-7,
    )


def test_binary_cross_entropy():
    """Check loss calculations for good and bad predictions."""

    # One positive and one negative observation.
    y = np.array([1, 0])

    # Good predictions: 0.9 for class 1, 0.2 for class 1.
    good_probabilities = np.array([[0.9], [0.2]])

    good_loss = _binary_cross_entropy(y, good_probabilities)

    # Calculate the expected loss by hand.
    expected = -(np.log(0.9) + np.log(0.8)) / 2

    assert np.isclose(good_loss, expected)

    # Bad predictions should have a higher loss.
    bad_probabilities = np.array([[0.3], [0.7]])

    bad_loss = _binary_cross_entropy(y, bad_probabilities)

    assert good_loss < bad_loss

    # Extreme probabilities should not produce infinity.
    extreme = np.array([[1.0], [0.0]])

    assert np.isfinite(_binary_cross_entropy(y, extreme))


def test_backpropagation():
    """Check backpropagation against a numerical gradient."""

    X = np.array(
        [
            [1.0, 2.0],
            [3.0, 1.0],
        ]
    )
    y = np.array([1, 0])

    # Fixed weights and biases.
    W1 = np.array(
        [
            [0.2, -0.1],
            [0.3, 0.4],
        ]
    )
    b1 = np.array([0.1, 0.0])

    W2 = np.array(
        [
            [0.6],
            [-0.2],
        ]
    )
    b2 = np.array([0.05])

    # Calculate predictions.
    hidden, probabilities = _forward(X, W1, b1, W2, b2)

    # Calculate gradients using backpropagation.
    dW1, db1, dW2, db2 = _backward(X, y, hidden, probabilities, W2)

    # Check gradient shapes.
    assert dW1.shape == W1.shape
    assert db1.shape == b1.shape
    assert dW2.shape == W2.shape
    assert db2.shape == b2.shape

    # Change one weight slightly in each direction
    epsilon = 1e-5

    W1_plus = W1.copy()
    W1_minus = W1.copy()

    W1_plus[0, 0] += epsilon
    W1_minus[0, 0] -= epsilon

    # Calculate losses with the modified weights.
    _, prob_plus = _forward(X, W1_plus, b1, W2, b2)
    _, prob_minus = _forward(X, W1_minus, b1, W2, b2)

    loss_plus = _binary_cross_entropy(y, prob_plus)
    loss_minus = _binary_cross_entropy(y, prob_minus)

    # Approximate the gradient numerically.
    numerical_gradient = (loss_plus - loss_minus) / (2 * epsilon)

    # Compare with the backpropagation gradient.
    assert np.isclose(
        dW1[0, 0],
        numerical_gradient,
        atol=1e-6,
    )


def test_mlp_training_reduces_loss():
    """Check that gradient descent improves the model."""

    # Simple dataset with two separable classes.
    X = np.array(
        [
            [-2.0],
            [-1.0],
            [1.0],
            [2.0],
        ]
    )

    y = np.array([0, 0, 1, 1])

    model = MLPClassifier(
        hidden_units=5,
        learning_rate=0.1,
        n_iterations=500,
        random_state=42,
    )

    model.fit(X, y)

    # Training should record one loss per iteration.
    assert len(model.loss_history_) == 500

    # The final recorded loss should be smaller.
    assert model.loss_history_[-1] < model.loss_history_[0]

    # This simple problem should be learned well.
    assert model.loss_history_[-1] < 0.1


def test_mlp_predictions():
    """Check predictions using learned weights."""

    # Simple binary classification problem.
    X = np.array(
        [
            [-2.0],
            [-1.0],
            [1.0],
            [2.0],
        ]
    )

    y = np.array([0, 0, 1, 1])

    # Train the neural network.
    model = MLPClassifier(
        hidden_units=5,
        learning_rate=0.1,
        n_iterations=500,
        random_state=42,
    ).fit(X, y)

    # Predict the training observations.
    probabilities = model.predict_proba(X)
    predictions = model.predict(X)

    # Check the output shapes.
    assert probabilities.shape == (4, 2)
    assert predictions.shape == (4,)

    # Each row's probabilities should sum to 1.
    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(4),
    )

    # All probabilities must be between 0 and 1.
    assert np.all((probabilities >= 0) & (probabilities <= 1))

    # The model should learn this simple training problem.
    np.testing.assert_array_equal(predictions, y)

    # Predict must agree with the probability threshold.
    expected = (probabilities[:, 1] > 0.5).astype(int)

    np.testing.assert_array_equal(predictions, expected)


def test_mlp_invalid_inputs():
    """Check that the model rejects invalid inputs."""

    X = np.array([[-1.0], [1.0]])
    y = np.array([0, 1])

    # Predictions before training should fail.
    with pytest.raises(RuntimeError):
        MLPClassifier().predict(X)

    # Labels must be binary.
    with pytest.raises(ValueError):
        MLPClassifier().fit(X, np.array([0, 2]))

    # Input features must be finite.
    with pytest.raises(ValueError):
        MLPClassifier().fit(np.array([[np.nan], [1.0]]), y)

    # Hyperparameters must be valid.
    with pytest.raises(ValueError):
        MLPClassifier(hidden_units=0).fit(X, y)

    with pytest.raises(ValueError):
        MLPClassifier(learning_rate=0).fit(X, y)

    with pytest.raises(ValueError):
        MLPClassifier(n_iterations=0).fit(X, y)

    # Prediction features must match training features.
    model = MLPClassifier(n_iterations=10).fit(X, y)

    with pytest.raises(ValueError):
        model.predict(np.array([[1.0, 2.0]]))


def test_mlp_reproducibility():
    """Check that a fixed random seed gives the same results."""

    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])

    model1 = MLPClassifier(
        n_iterations=100,
        random_state=42,
    ).fit(X, y)

    model2 = MLPClassifier(
        n_iterations=100,
        random_state=42,
    ).fit(X, y)

    np.testing.assert_allclose(
        model1.predict_proba(X),
        model2.predict_proba(X),
    )

    np.testing.assert_allclose(
        model1.loss_history_,
        model2.loss_history_,
    )


def test_mlp_against_sklearn():
    """Compare my MLP predictions with scikit-learn"""

    X = np.array(
        [
            [-3.0],
            [-2.0],
            [-1.0],
            [1.0],
            [2.0],
            [3.0],
        ]
    )

    y = np.array([0, 0, 0, 1, 1, 1])

    # My implementation
    my_model = MLPClassifier(
        hidden_units=5,
        learning_rate=0.1,
        n_iterations=1000,
        random_state=42,
    ).fit(X, y)

    # Trusted reference implementation.
    reference = SklearnMLPClassifier(
        hidden_layer_sizes=(5,),
        activation="relu",
        solver="lbfgs",
        max_iter=1000,
        random_state=42,
    ).fit(X, y)

    # Both should correctly classify this simple dataset.
    np.testing.assert_array_equal(my_model.predict(X), y)

    np.testing.assert_array_equal(
        my_model.predict(X),
        reference.predict(X),
    )
