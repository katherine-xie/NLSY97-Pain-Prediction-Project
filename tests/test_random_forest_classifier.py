import numpy as np

from dsm_project.algorithms.student.random_forest_classifier import (
    _bootstrap_sample,
)


def test_bootstrap_sample():
    """Check bootstrap sampling and reproducibility."""

    X = np.arange(10).reshape(-1, 1)
    y = np.arange(10) % 2

    # Create a bootstrap sample.
    rng = np.random.default_rng(42)
    X_sample, y_sample = _bootstrap_sample(X, y, rng)

    # The sample should contain the same number of rows.
    assert X_sample.shape == X.shape
    assert y_sample.shape == y.shape

    # Features and labels should remain correctly paired.
    np.testing.assert_array_equal(y_sample, X_sample[:, 0] % 2)

    # A bootstrap sample can contain repeated observations.
    assert len(np.unique(X_sample)) < len(X)

    # The same random seed should produce the same sample.
    rng_again = np.random.default_rng(42)
    X_again, y_again = _bootstrap_sample(X, y, rng_again)

    np.testing.assert_array_equal(X_sample, X_again)
    np.testing.assert_array_equal(y_sample, y_again)
 