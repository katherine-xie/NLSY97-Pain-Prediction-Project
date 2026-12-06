import numpy as np
import pytest
from sklearn.cluster import DBSCAN as SklearnDBSCAN
from sklearn.metrics import adjusted_rand_score

from dsm_project.algorithms.student.dbscan import DBSCAN


def test_dbscan_known_clusters() -> None:
    """DBSCAN should recover two clusters and one noise point."""

    X = np.array(
        [
            [0.0],
            [0.1],
            [0.2],
            [5.0],
            [5.1],
            [5.2],
            [10.0],
        ]
    )

    model = DBSCAN(
        eps=0.25,
        min_samples=3,
    ).fit(X)

    np.testing.assert_array_equal(
        model.labels_,
        [0, 0, 0, 1, 1, 1, -1],
    )

    np.testing.assert_array_equal(
        model.core_sample_indices_,
        np.arange(6),
    )

    assert model.n_features_in_ == 1


def test_dbscan_border_point() -> None:
    """An earlier noise point should become a border point."""

    X = np.array(
        [
            [0.0],
            [0.9],
            [1.0],
            [1.1],
        ]
    )

    model = DBSCAN(
        eps=1.0,
        min_samples=4,
    ).fit(X)

    np.testing.assert_array_equal(
        model.labels_,
        [0, 0, 0, 0],
    )

    np.testing.assert_array_equal(
        model.core_sample_indices_,
        [1, 2],
    )


def test_dbscan_density_expansion() -> None:
    """Clusters should expand through connected core points."""

    X = np.arange(5, dtype=float).reshape(-1, 1)

    model = DBSCAN(
        eps=1.0,
        min_samples=3,
    ).fit(X)

    np.testing.assert_array_equal(
        model.labels_,
        [0, 0, 0, 0, 0],
    )

    np.testing.assert_array_equal(
        model.core_sample_indices_,
        [1, 2, 3],
    )


def test_dbscan_all_noise() -> None:
    """Isolated observations should all be labeled as noise."""

    X = np.array(
        [
            [0.0],
            [5.0],
            [10.0],
        ]
    )

    model = DBSCAN(
        eps=0.5,
        min_samples=2,
    ).fit(X)

    np.testing.assert_array_equal(
        model.labels_,
        [-1, -1, -1],
    )

    assert model.core_sample_indices_.size == 0


def test_dbscan_matches_sklearn() -> None:
    """Cluster assignments and core points should match sklearn."""

    X = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.0],
            [0.0, 0.1],
            [5.0, 5.0],
            [5.1, 5.0],
            [5.0, 5.1],
            [10.0, 10.0],
        ]
    )

    model = DBSCAN(
        eps=0.3,
        min_samples=3,
    ).fit(X)

    reference = SklearnDBSCAN(
        eps=0.3,
        min_samples=3,
    ).fit(X)

    assert adjusted_rand_score(
        model.labels_,
        reference.labels_,
    ) == pytest.approx(1.0)

    np.testing.assert_array_equal(
        model.labels_ == -1,
        reference.labels_ == -1,
    )

    np.testing.assert_array_equal(
        model.core_sample_indices_,
        reference.core_sample_indices_,
    )


def test_dbscan_reproducibility() -> None:
    """Repeated fits should produce identical cluster labels."""

    X = np.array(
        [
            [0.0],
            [0.1],
            [5.0],
            [5.1],
        ]
    )

    first = DBSCAN(
        eps=0.2,
        min_samples=2,
    ).fit_predict(X)

    second = DBSCAN(
        eps=0.2,
        min_samples=2,
    ).fit_predict(X)

    np.testing.assert_array_equal(first, second)

    assert first.shape == (4,)


@pytest.mark.parametrize(
    "parameters",
    [
        {"eps": 0.0},
        {"eps": -1.0},
        {"eps": np.inf},
        {"min_samples": 0},
        {"min_samples": 2.5},
    ],
)
def test_dbscan_invalid_parameters(parameters: dict) -> None:
    """DBSCAN should reject invalid hyperparameters."""

    X = np.array([[0.0], [1.0]])

    with pytest.raises(ValueError):
        DBSCAN(**parameters).fit(X)


@pytest.mark.parametrize(
    "X",
    [
        np.array([1.0, 2.0]),
        np.array([[np.nan]]),
        np.empty((0, 2)),
    ],
)
def test_dbscan_invalid_input(X: np.ndarray) -> None:
    """DBSCAN should reject invalid feature matrices."""

    with pytest.raises(ValueError):
        DBSCAN().fit(X)
