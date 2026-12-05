from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Convert values into numbers between 0 and 1."""

    # Prevent overflow when calculating the exponential.
    z = np.clip(z, -500, 500)

    return 1 / (1 + np.exp(-z))


def _relu(z: np.ndarray) -> np.ndarray:
    """Replace negative values with zero."""

    return np.maximum(0, z)


def _forward(
    X: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate hidden-layer activations and output probabilities."""

    # Hidden layer: weighted inputs, biases, and ReLU.
    hidden = _relu(X @ W1 + b1)

    # Output layer: weighted hidden values and sigmoid.
    probabilities = _sigmoid(hidden @ W2 + b2)

    return hidden, probabilities


def _binary_cross_entropy(
    y: np.ndarray,
    probabilities: np.ndarray,
) -> float:
    """Calculate average binary cross-entropy loss."""

    # Convert labels to a column vector.
    y = np.asarray(y).reshape(-1, 1)

    # Convert probabilities to an array.
    probabilities = np.asarray(probabilities, dtype=float)

    if probabilities.shape != y.shape:
        raise ValueError("y and probabilities must have matching shapes")

    # Prevent log(0), which is undefined.
    probabilities = np.clip(probabilities, 1e-12, 1 - 1e-12)

    # Calculate the loss for each observation.
    losses = -(
        y * np.log(probabilities)
        + (1 - y) * np.log(1 - probabilities)
    )

    # Return the average loss.
    return float(np.mean(losses))


def _backward(
    X: np.ndarray,
    y: np.ndarray,
    hidden: np.ndarray,
    probabilities: np.ndarray,
    W2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calculate gradients using backpropagation."""

    # Convert labels to a column vector
    y = np.asarray(y).reshape(-1, 1)

    # Number of training observations
    n = len(X)

    # Calculate the output-layer error
    output_error = (probabilities - y) / n

    # Calculate output-layer gradients
    dW2 = hidden.T @ output_error
    db2 = np.sum(output_error, axis=0)

    # Propagate the error to the hidden layer
    hidden_error = (output_error @ W2.T) * (hidden > 0)

    # Calculate hidden-layer gradients
    dW1 = X.T @ hidden_error
    db1 = np.sum(hidden_error, axis=0)

    return dW1, db1, dW2, db2


class MLPClassifier(ClassifierMixin, BaseEstimator):
    """Binary neural network classifier with one hidden layer."""

    def __init__(
        self,
        hidden_units: int = 5,
        learning_rate: float = 0.1,
        n_iterations: int = 500,
        random_state: int | None = 42,
    ) -> None:
        self.hidden_units = hidden_units
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> MLPClassifier:
        """Train the neural network using gradient descent."""

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        # Validate training data.
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a nonempty 2D array")

        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must have one label per row")

        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        if not np.isin(y, [0, 1]).all():
            raise ValueError("y must contain only 0 or 1")

        # Validate model parameters.
        if type(self.hidden_units) is not int or self.hidden_units < 1:
            raise ValueError("hidden_units must be a positive integer")

        if type(self.n_iterations) is not int or self.n_iterations < 1:
            raise ValueError("n_iterations must be a positive integer")

        if (
            type(self.learning_rate) not in (int, float)
            or not np.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("learning_rate must be positive and finite")

        if self.random_state is not None and (
            type(self.random_state) is not int
            or self.random_state < 0
        ):
            raise ValueError("random_state must be a nonnegative integer")

        # Initialize random weights and zero biases.
        rng = np.random.default_rng(self.random_state)
        n_features = X.shape[1]

        self.W1_ = rng.normal(
            0, np.sqrt(2 / n_features),
            size=(n_features, self.hidden_units),
        )
        self.b1_ = np.zeros(self.hidden_units)

        self.W2_ = rng.normal(
            0, np.sqrt(1 / self.hidden_units),
            size=(self.hidden_units, 1),
        )
        self.b2_ = np.zeros(1)

        # Record the loss during training.
        self.loss_history_ = []

        for _ in range(self.n_iterations):

            # Step 1: Forward propagation.
            hidden, probabilities = _forward(
                X, self.W1_, self.b1_, self.W2_, self.b2_
            )

            # Step 2: Calculate and record the loss.
            loss = _binary_cross_entropy(y, probabilities)
            self.loss_history_.append(loss)

            # Step 3: Backpropagation.
            dW1, db1, dW2, db2 = _backward(
                X, y, hidden, probabilities, self.W2_
            )

            # Step 4: Gradient descent.
            self.W1_ -= self.learning_rate * dW1
            self.b1_ -= self.learning_rate * db1
            self.W2_ -= self.learning_rate * dW2
            self.b2_ -= self.learning_rate * db2

        self.n_features_in_ = n_features
        self.classes_ = np.array([0, 1])

        return self


    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities for classes 0 and 1."""

        # Make sure the model has been trained.
        if not hasattr(self, "W1_"):
            raise RuntimeError("Fit the model before predicting")

        X = np.asarray(X, dtype=float)

        # Validate the prediction data.
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("X has the wrong number of features")

        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        # Use the learned weights for forward propagation.
        _, probabilities = _forward(
            X,
            self.W1_,
            self.b1_,
            self.W2_,
            self.b2_,
        )

        # Convert probabilities from (n, 1) to (n,).
        probability_one = probabilities.ravel()

        # Return probabilities for both classes.
        return np.column_stack(
            [1 - probability_one, probability_one]
        )


    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict binary class labels."""

        # Get the estimated class probabilities.
        probabilities = self.predict_proba(X)

        # Predict class 1 when its probability exceeds 0.5.
        return (probabilities[:, 1] > 0.5).astype(int)
