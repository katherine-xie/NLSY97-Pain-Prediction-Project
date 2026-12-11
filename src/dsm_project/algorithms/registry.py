"""Explicit registry for student-owned algorithm implementations"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dsm_project.algorithms.linear import BatchLinearRegressor
from dsm_project.algorithms.student.adaboost_classifier import AdaBoostClassifier
from dsm_project.algorithms.student.dbscan import DBSCAN
from dsm_project.algorithms.student.decision_tree_classifier import (
    DecisionTreeClassifier,
)
from dsm_project.algorithms.student.decision_tree_regressor import (
    DecisionTreeRegressor,
)
from dsm_project.algorithms.student.kmeans import KMeans
from dsm_project.algorithms.student.knn_classifier import KNNClassifier
from dsm_project.algorithms.student.linear_regression import LinearRegression
from dsm_project.algorithms.student.logistic_regression import BatchLogisticRegression
from dsm_project.algorithms.student.mlp_classifier import MLPClassifier
from dsm_project.algorithms.student.pca import PCA
from dsm_project.algorithms.student.random_forest_classifier import (
    RandomForestClassifier,
)

EstimatorFactory = Callable[..., Any]

# The transparent linear regressor is the completed exemplar. Students add
# reviewed implementations here; trusted-library references do not belong in
# this mapping.
STUDENT_ALGORITHMS: dict[str, EstimatorFactory] = {
    "adaboost_classifier": AdaBoostClassifier,
    "batch_linear_regression": BatchLinearRegressor,
    "batch_logistic_regression": BatchLogisticRegression,
    "dbscan": DBSCAN,
    "decision_tree_classifier": DecisionTreeClassifier,
    "decision_tree_regressor": DecisionTreeRegressor,
    "kmeans": KMeans,
    "knn_classifier": KNNClassifier,
    "linear_regression": LinearRegression,
    "mlp_classifier": MLPClassifier,
    "pca": PCA,
    "random_forest_classifier": RandomForestClassifier,
}


def registered_student_algorithms() -> tuple[str, ...]:
    """Return stable public names for student-owned implementations"""

    return tuple(sorted(STUDENT_ALGORITHMS))


def create_student_algorithm(name: str, **parameters: Any) -> Any:
    """
    Construct a registered student algorithm

    Parameters
    ----------
    name
        Stable registry name recorded in configuration and model metadata
    **parameters
        Explicit constructor parameters for the selected estimator

    Raises
    ------
    ValueError
        If `name` has not been registered as student-owned code
    """

    try:
        factory = STUDENT_ALGORITHMS[name]
    except KeyError as error:
        choices = ", ".join(registered_student_algorithms())
        message = f"Unknown student algorithm {name!r}; choose from: {choices}"
        raise ValueError(message) from error
    return factory(**parameters)
