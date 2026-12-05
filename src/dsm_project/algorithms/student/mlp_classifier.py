import numpy as np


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
