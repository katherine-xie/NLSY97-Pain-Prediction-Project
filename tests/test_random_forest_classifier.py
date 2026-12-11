import numpy as np

from dsm_project.algorithms.student.random_forest_classifier import (
    RandomForestClassifier,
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


def test_forest_training():
    """Check that multiple trees are trained reproducibly."""

    X = np.array(
        [
            [0, 0],
            [1, 1],
            [2, 0],
            [3, 1],
            [4, 0],
            [5, 1],
        ]
    )

    y = np.array([0, 0, 0, 1, 1, 1])

    # Train a forest containing five trees.
    forest = RandomForestClassifier(
        n_estimators=5,
        max_depth=2,
        random_state=42,
    )

    forest.fit(X, y)

    # Check that five trained trees were created.
    assert len(forest.estimators_) == 5

    for tree in forest.estimators_:
        assert hasattr(tree, "tree_")

    # With two features, the default uses one per split.
    assert forest.max_features_ == 1

    # Train another forest using the same seed.
    forest2 = RandomForestClassifier(
        n_estimators=5,
        max_depth=2,
        random_state=42,
    ).fit(X, y)

    # Both forests should contain identical trees.
    for tree1, tree2 in zip(forest.estimators_, forest2.estimators_, strict=False):
        assert tree1.tree_ == tree2.tree_


def test_forest_predictions():
    """Check forest predictions and probability averaging."""

    X = np.array(
        [
            [0, 0],
            [1, 1],
            [2, 0],
            [3, 1],
            [4, 0],
            [5, 1],
        ]
    )

    y = np.array([0, 0, 0, 1, 1, 1])

    # Train the random forest.
    forest = RandomForestClassifier(
        n_estimators=5,
        max_depth=2,
        random_state=42,
    ).fit(X, y)

    X_test = np.array(
        [
            [0.5, 0],
            [4.5, 1],
        ]
    )

    # Get probabilities and predictions.
    probabilities = forest.predict_proba(X_test)
    predictions = forest.predict(X_test)

    # Check output dimensions.
    assert probabilities.shape == (2, 2)
    assert predictions.shape == (2,)

    # Probabilities must sum to 1.
    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        [1.0, 1.0],
    )

    # Calculate the average manually from individual trees.
    tree_probabilities = [tree.predict_proba(X_test) for tree in forest.estimators_]

    expected_probabilities = np.mean(
        tree_probabilities,
        axis=0,
    )

    np.testing.assert_allclose(
        probabilities,
        expected_probabilities,
    )

    # Labels must follow the 0.5 decision rule.
    expected_predictions = (probabilities[:, 1] > 0.5).astype(int)

    np.testing.assert_array_equal(
        predictions,
        expected_predictions,
    )
