import numpy as np
import pytest

from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.exceptions import NotFittedError
from sklearn.metrics import adjusted_rand_score

from dsm_project.algorithms.student.kmeans import KMeans


def test_kmeans_known_solution() -> None:
    """K-means should recover analytically known centroids"""

    X = np.array(
        [
            [0.0],
            [2.0],
            [10.0],
            [12.0],
        ]
    )

    model = KMeans(
        n_clusters=2,
        random_state=42,
    ).fit(X)

    np.testing.assert_allclose(
        np.sort(model.cluster_centers_.ravel()),
        [1.0, 11.0],
    )

    assert model.inertia_ == pytest.approx(4.0)
    assert model.labels_.shape == (4,)


def test_kmeans_predict() -> None:
    """Predictions should use the learned cluster centroids"""

    X = np.array(
        [
            [0.0],
            [2.0],
            [10.0],
            [12.0],
        ]
    )

    model = KMeans(
        n_clusters=2,
        random_state=42,
    )

    labels = model.fit_predict(X)

    np.testing.assert_array_equal(
        model.predict(X),
        labels,
    )

    predictions = model.predict(np.array([[1.0], [11.0]]))

    np.testing.assert_array_equal(
        predictions,
        [labels[0], labels[-1]],
    )

    with pytest.raises(ValueError):
        model.predict(np.array([[1.0, 2.0]]))


def test_kmeans_reproducibility() -> None:
    """Identical random seeds should produce identical results"""

    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 2))

    first = KMeans(random_state=42).fit(X)
    second = KMeans(random_state=42).fit(X)

    np.testing.assert_array_equal(
        first.labels_,
        second.labels_,
    )

    np.testing.assert_allclose(
        first.cluster_centers_,
        second.cluster_centers_,
    )

    assert first.inertia_ == second.inertia_


def test_kmeans_matches_sklearn() -> None:
    """K-means should agree with sklearn on separated clusters."""

    X = np.array(
        [
            [0.0, 0.0],
            [0.0, 2.0],
            [2.0, 0.0],
            [10.0, 10.0],
            [10.0, 12.0],
            [12.0, 10.0],
        ]
    )

    model = KMeans(
        n_clusters=2,
        random_state=42,
    ).fit(X)

    reference = SklearnKMeans(
        n_clusters=2,
        n_init=10,
        random_state=42,
    ).fit(X)

    assert adjusted_rand_score(
        model.labels_,
        reference.labels_,
    ) == pytest.approx(1.0)

    assert model.inertia_ == pytest.approx(reference.inertia_)


@pytest.mark.parametrize(
    "parameters",
    [
        {"n_clusters": 0},
        {"n_clusters": 5},
        {"n_init": 0},
        {"max_iter": 0},
        {"tol": -1.0},
    ],
)
def test_kmeans_invalid_parameters(parameters: dict) -> None:
    """K-means should reject invalid hyperparameters"""

    X = np.array(
        [
            [0.0],
            [2.0],
            [10.0],
            [12.0],
        ]
    )

    with pytest.raises(ValueError):
        KMeans(**parameters).fit(X)


def test_kmeans_invalid_input() -> None:
    """K-means should reject nonfinite observations"""

    X = np.array(
        [
            [0.0],
            [np.nan],
            [2.0],
        ]
    )

    with pytest.raises(ValueError):
        KMeans().fit(X)


def test_kmeans_unfitted_model() -> None:
    """Prediction before fitting should raise an error"""

    with pytest.raises(NotFittedError):
        KMeans().predict(np.array([[1.0]]))
