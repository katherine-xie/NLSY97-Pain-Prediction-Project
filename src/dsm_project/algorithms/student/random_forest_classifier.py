import numpy as np


def _bootstrap_sample(
    X: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a bootstrap sample of the training data"""

    # Number of training observations
    num_samples = len(X)

    # Randomly select row indices with replacement
    indices = rng.integers(0, num_samples, size=num_samples)

    # Select the corresponding features and labels
    X_sample = X[indices]
    y_sample = y[indices]

    return X_sample, y_sample
