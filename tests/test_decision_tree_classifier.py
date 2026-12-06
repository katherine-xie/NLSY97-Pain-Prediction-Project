import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier as SklearnDecisionTreeClassifier

from dsm_project.algorithms.student.decision_tree_classifier import (
    DecisionTreeClassifier,
    _best_split,
    _build_tree,
    _gini_impurity,
)


def test_gini_impurity():
    """Check Gini impurity for simple known examples"""

    # All observations belong to one class.
    pure_labels = np.array([0, 0, 0, 0])
    assert np.isclose(_gini_impurity(pure_labels), 0.0)

    # Half of the observations belong to each class.
    mixed_labels = np.array([0, 0, 1, 1])
    assert np.isclose(_gini_impurity(mixed_labels), 0.5)

    # Three observations belong to class 0, one to class 1.
    uneven_labels = np.array([0, 0, 0, 1])
    assert np.isclose(_gini_impurity(uneven_labels), 0.375)


def test_best_split():
    """Check that the algorithm finds the best split"""

    # Four observations
    X = np.array(
        [
            [1, 0],
            [2, 1],
            [3, 0],
            [4, 1],
        ]
    )

    y = np.array([0, 0, 1, 1])

    # Find the best split
    result = _best_split(X, y)

    # Feature 0, threshold 2.5 separates the classes
    assert result == (0, 2.5)


def test_build_tree():
    """Check that the tree creates the correct branches"""

    X = np.array(
        [
            [1, 0],
            [2, 1],
            [3, 0],
            [4, 1],
        ]
    )

    y = np.array([0, 0, 1, 1])

    # Build a small decision tree
    tree = _build_tree(X, y, max_depth=2)

    # The first split should use feature 0 at 2.5
    assert tree["feature"] == 0
    assert tree["threshold"] == 2.5

    # The left group should predict class 0
    assert tree["left"]["prediction"] == 0

    # The right group should predict class 1
    assert tree["right"]["prediction"] == 1


def test_decision_tree_predictions():
    """Check that the decision tree predicts correctly"""

    # Training observations
    X_train = np.array(
        [
            [1, 0],
            [2, 1],
            [3, 0],
            [4, 1],
        ]
    )

    y_train = np.array([0, 0, 1, 1])

    # Train the decision tree
    model = DecisionTreeClassifier(max_depth=2)
    model.fit(X_train, y_train)

    # Predict two new observations
    X_test = np.array(
        [
            [1.5, 0],
            [3.5, 1],
        ]
    )

    predictions = model.predict(X_test)

    # Check predictions
    np.testing.assert_array_equal(predictions, [0, 1])


def test_predict_probabilities():
    """Check that the tree calculates probabilities correctly"""

    X = np.array([[0], [0], [1], [1]])
    y = np.array([0, 1, 1, 1])

    model = DecisionTreeClassifier(max_depth=1)
    model.fit(X, y)

    # Make predictions for two observations
    X_test = np.array([[0], [1]])

    probabilities = model.predict_proba(X_test)

    # The first leaf contains one 0 and one 1
    # The second leaf contains two 1s
    expected = [
        [0.5, 0.5],
        [0.0, 1.0],
    ]

    np.testing.assert_allclose(probabilities, expected)


def test_against_sklearn():
    """Compare my decision tree with scikit-learn"""

    X = np.array([[0], [0], [1], [1]])
    y = np.array([0, 1, 1, 1])

    X_test = np.array([[0], [1]])

    # My implementation
    my_model = DecisionTreeClassifier(max_depth=1)
    my_model.fit(X, y)

    # Scikit-learn implementation
    reference = SklearnDecisionTreeClassifier(
        max_depth=1,
        criterion="gini",
        random_state=42,
    )
    reference.fit(X, y)

    # Compare predicted classes
    np.testing.assert_array_equal(
        my_model.predict(X_test),
        reference.predict(X_test),
    )

    # Compare predicted probabilities
    np.testing.assert_allclose(
        my_model.predict_proba(X_test),
        reference.predict_proba(X_test),
    )


def test_invalid_inputs():
    """Check that the classifier rejects invalid inputs"""

    X = np.array([[0], [1], [2], [3]])
    y = np.array([0, 0, 1, 1])

    # Maximum depth must be positive
    with pytest.raises(ValueError):
        DecisionTreeClassifier(max_depth=0).fit(X, y)

    # Minimum split size must be at least 2
    with pytest.raises(ValueError):
        DecisionTreeClassifier(min_samples_split=1).fit(X, y)

    # Only binary labels are supported
    with pytest.raises(ValueError):
        DecisionTreeClassifier().fit(X, [0, 1, 2, 3])

    # Prediction before fitting should raise an error
    with pytest.raises(RuntimeError):
        DecisionTreeClassifier().predict([[1]])

    # Prediction data must have the correct dimensions
    model = DecisionTreeClassifier().fit(X, y)

    with pytest.raises(ValueError):
        model.predict([[1, 2]])


def test_random_feature_selection():
    """Check that splits use only the selected features."""

    # Feature 0 can separate the classes.
    # Feature 1 is constant and cannot separate them.
    X = np.array(
        [
            [0, 10],
            [1, 10],
            [2, 10],
            [3, 10],
        ]
    )

    y = np.array([0, 0, 1, 1])

    # Seed 0 selects feature 1.
    result = _best_split(
        X,
        y,
        max_features=1,
        rng=np.random.default_rng(0),
    )

    # No useful split exists using only feature 1.
    assert result is None

    # Seed 1 selects feature 0.
    result = _best_split(
        X,
        y,
        max_features=1,
        rng=np.random.default_rng(1),
    )

    # Feature 0 separates the classes at 1.5.
    assert result == (0, 1.5)


def test_random_features_during_tree_building():
    """Check random feature selection and reproducibility"""

    # Only feature 0 can separate the classes
    X = np.array(
        [
            [0, 10],
            [1, 10],
            [2, 10],
            [3, 10],
        ]
    )
    y = np.array([0, 0, 1, 1])

    # Fit two trees using the same random seed
    tree1 = DecisionTreeClassifier(
        max_features=1,
        random_state=1,
    ).fit(X, y)

    tree2 = DecisionTreeClassifier(
        max_features=1,
        random_state=1,
    ).fit(X, y)

    # Both trees should have identical structures
    assert tree1.tree_ == tree2.tree_

    # This seed selects feature 0 at the root
    assert tree1.tree_["feature"] == 0

    # This seed selects feature 1, which is constant
    tree3 = DecisionTreeClassifier(
        max_features=1,
        random_state=0,
    ).fit(X, y)

    # No useful root split is available from feature 1
    assert "feature" not in tree3.tree_
