import numpy as np
import pytest
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.exceptions import NotFittedError

from dsm_project.algorithms.student.pca import PCA


def test_pca_output_shape():
    """PCA should reduce data to the requested dimensions."""

    X = np.array(
        [
            [1.0, 2.0, 3.0],
            [2.0, 4.0, 2.0],
            [3.0, 6.0, 1.0],
            [4.0, 8.0, 0.0],
        ]
    )

    model = PCA(n_components=2)
    X_transformed = model.fit_transform(X)

    assert X_transformed.shape == (4, 2)
    assert model.components_.shape == (2, 3)


def test_pca_explained_variance():
    """Perfectly correlated data should have one dominant component."""

    X = np.array(
        [
            [1.0, 2.0],
            [2.0, 4.0],
            [3.0, 6.0],
            [4.0, 8.0],
        ]
    )

    model = PCA(n_components=2).fit(X)

    np.testing.assert_allclose(
        model.explained_variance_ratio_,
        [1.0, 0.0],
        atol=1e-10,
    )


def test_pca_reconstruction():
    """Retaining all components should reconstruct the original data."""

    X = np.array(
        [
            [1.0, 2.0],
            [3.0, 1.0],
            [5.0, 4.0],
            [2.0, 6.0],
        ]
    )

    model = PCA(n_components=2)
    X_transformed = model.fit_transform(X)
    X_reconstructed = model.inverse_transform(X_transformed)

    np.testing.assert_allclose(
        X_reconstructed,
        X,
        atol=1e-10,
    )


def test_pca_matches_sklearn():
    """Explained variance and component subspace should match sklearn."""

    rng = np.random.default_rng(42)
    X = rng.normal(size=(100, 4))

    model = PCA(n_components=2).fit(X)
    reference = SklearnPCA(n_components=2).fit(X)

    np.testing.assert_allclose(
        model.explained_variance_ratio_,
        reference.explained_variance_ratio_,
        atol=1e-10,
    )

    np.testing.assert_allclose(
        model.components_.T @ model.components_,
        reference.components_.T @ reference.components_,
        atol=1e-10,
    )


def test_pca_invalid_n_components():
    """PCA should reject an invalid number of components."""

    X = np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ]
    )

    with pytest.raises(ValueError):
        PCA(n_components=3).fit(X)


def test_pca_unfitted_model():
    """Transforming data before fitting should raise an error."""

    model = PCA(n_components=2)
    X = np.array([[1.0, 2.0]])

    with pytest.raises(NotFittedError):
        model.transform(X)


def test_pca_invalid_input():
    """PCA should reject invalid input data."""

    X = np.array(
        [
            [1.0, 2.0],
            [np.nan, 4.0],
        ]
    )

    with pytest.raises(ValueError):
        PCA(n_components=2).fit(X)
