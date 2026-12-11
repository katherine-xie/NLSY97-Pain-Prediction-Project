from __future__ import annotations

from collections import deque

import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin


class DBSCAN(ClusterMixin, BaseEstimator):
    """
    Density-based spatial clustering using Euclidean distance.

    Parameters
    ----------
    eps : float, default=0.5
        Maximum distance between neighboring observations.
    min_samples : int, default=5
        Minimum neighborhood size, including the point itself,
        required for a core point.

    Attributes
    ----------
    labels_ : ndarray
        Cluster labels for training observations.
        Noise is labeled -1.
    core_sample_indices_ : ndarray
        Indices of all core observations.
    n_features_in_ : int
        Number of features in the training data.
    """

    def __init__(
        self,
        eps: float = 0.5,
        min_samples: int = 5,
    ) -> None:
        self.eps = eps
        self.min_samples = min_samples

    def _region_query(self, X: np.ndarray, index: int) -> np.ndarray:
        """Return indices of observations within eps of a point."""

        distances = np.linalg.norm(X - X[index], axis=1)

        return np.flatnonzero(distances <= self.eps)

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> DBSCAN:
        """Discover clusters and identify noise observations."""

        X = np.asarray(X, dtype=float)

        # Validate input data.
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a nonempty 2D array")

        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        # Validate eps.
        if (
            isinstance(self.eps, (bool, np.bool_))
            or not isinstance(self.eps, (int, float, np.integer, np.floating))
            or not np.isfinite(self.eps)
            or self.eps <= 0
        ):
            raise ValueError("eps must be finite and positive")

        # Validate min_samples.
        if (
            isinstance(self.min_samples, (bool, np.bool_))
            or not isinstance(self.min_samples, (int, np.integer))
            or self.min_samples < 1
        ):
            raise ValueError("min_samples must be a positive integer")

        n_samples = X.shape[0]

        # Initialize observation states.
        labels = np.full(n_samples, -1, dtype=int)
        visited = np.zeros(n_samples, dtype=bool)
        core_points = np.zeros(n_samples, dtype=bool)

        cluster_id = 0

        # Examine each observation.
        for i in range(n_samples):
            if visited[i]:
                continue

            visited[i] = True
            neighbors = self._region_query(X, i)

            # Non-core points may later become border points.
            if len(neighbors) < self.min_samples:
                continue

            # Start a new cluster from a core point.
            core_points[i] = True
            labels[i] = cluster_id

            queue = deque(neighbors)
            queued = set(neighbors)

            # Expand the cluster through connected core points.
            while queue:
                j = queue.popleft()

                if not visited[j]:
                    visited[j] = True
                    new_neighbors = self._region_query(X, j)

                    if len(new_neighbors) >= self.min_samples:
                        core_points[j] = True

                        for neighbor in new_neighbors:
                            if neighbor not in queued:
                                queue.append(neighbor)
                                queued.add(neighbor)

                # Assign unassigned points, including earlier noise.
                if labels[j] == -1:
                    labels[j] = cluster_id

            cluster_id += 1

        # Store fitted attributes.
        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(core_points)
        self.n_features_in_ = X.shape[1]

        return self

    def fit_predict(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        """Fit the model and return cluster labels."""

        return self.fit(X, y).labels_
