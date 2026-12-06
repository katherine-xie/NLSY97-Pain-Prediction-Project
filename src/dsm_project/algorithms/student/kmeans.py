from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.utils.validation import check_is_fitted


class KMeans(ClusterMixin, BaseEstimator):
    """
    K-means clustering using Lloyd's algorithm.

    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters to form.
    n_init : int, default=10
        Number of independent centroid initializations.
    max_iter : int, default=300
        Maximum number of iterations per initialization.
    tol : float, default=1e-4
        Convergence tolerance for centroid movement.
    random_state : int or None, default=None
        Random seed for reproducibility.

    Attributes
    ----------
    cluster_centers_ : ndarray
        Coordinates of the learned cluster centroids.
    labels_ : ndarray
        Cluster assignments for the training observations.
    inertia_ : float
        Within-cluster sum of squared distances.
    n_iter_ : int
        Number of iterations in the best initialization.
    n_features_in_ : int
        Number of features in the training data.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    @staticmethod
    def _validate_X(X: np.ndarray) -> np.ndarray:
        """Validate and convert the input feature matrix."""
        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a nonempty 2D array")

        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        return X

    @staticmethod
    def _squared_distances(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
        """Calculate squared distances to every centroid."""
        differences = X[:, np.newaxis, :] - centers[np.newaxis, :, :]

        return np.sum(differences**2, axis=2)

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> KMeans:
        """Learn centroids from unlabeled observations."""

        X = self._validate_X(X)

        # Validate integer hyperparameters.
        for name in ("n_clusters", "n_init", "max_iter"):
            value = getattr(self, name)

            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer")

        if not np.isfinite(self.tol) or self.tol < 0:
            raise ValueError("tol must be finite and nonnegative")

        # Identify distinct observations for initialization.
        unique_rows = np.unique(X, axis=0)

        if self.n_clusters > len(unique_rows):
            raise ValueError("n_clusters exceeds the number of distinct observations")

        rng = np.random.default_rng(self.random_state)

        best_inertia = np.inf

        # Repeat clustering with different initial centroids.
        for _ in range(self.n_init):
            # Randomly select distinct initial centroids.
            indices = rng.choice(
                len(unique_rows),
                self.n_clusters,
                replace=False,
            )

            centers = unique_rows[indices].copy()

            for _iteration in range(1, self.max_iter + 1):
                # Assign observations to their nearest centroid.
                distances = self._squared_distances(X, centers)
                labels = np.argmin(distances, axis=1)

                new_centers = centers.copy()

                # Identify observations farthest from their centroids.
                nearest_distances = distances[np.arange(len(X)), labels]

                farthest_indices = iter(np.argsort(nearest_distances)[::-1])

                # Update centroids using cluster means.
                for k in range(self.n_clusters):
                    members = X[labels == k]

                    if len(members) > 0:
                        new_centers[k] = members.mean(axis=0)
                    else:
                        # Reinitialize an empty cluster.
                        new_centers[k] = X[next(farthest_indices)]

                # Measure total centroid movement.
                shift = np.linalg.norm(new_centers - centers)

                centers = new_centers

                # Stop when centroid movement becomes small.
                if shift <= self.tol:
                    break

            # Calculate final cluster assignments and inertia.
            distances = self._squared_distances(X, centers)
            labels = np.argmin(distances, axis=1)

            inertia = float(np.sum(distances[np.arange(len(X)), labels]))

            # Retain the initialization with the lowest inertia.
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers.copy()
                best_labels = labels.copy()
                best_n_iter = _iteration

        # Store fitted attributes.
        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.n_iter_ = best_n_iter
        self.n_features_in_ = X.shape[1]

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Assign new observations to their nearest learned centroid."""

        check_is_fitted(self, "cluster_centers_")

        X = self._validate_X(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has an incorrect number of features")

        distances = self._squared_distances(X, self.cluster_centers_)

        return np.argmin(distances, axis=1)

    def fit_predict(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        """Fit the model and return its cluster assignments."""

        return self.fit(X, y).labels_
