import numpy as np

from dsm_project.algorithms.student.decision_tree_classifier import (
    _best_split,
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
    X = np.array([
        [1, 0],
        [2, 1],
        [3, 0],
        [4, 1],
    ])

    y = np.array([0, 0, 1, 1])

    # Find the best split
    result = _best_split(X, y)

    # Feature 0, threshold 2.5 separates the classes
    assert result == (0, 2.5)

