import numpy as np


class KMeans:
    def __init__(self, n_clusters=3, max_iter=300, tol=1e-6, random_state=42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        indices = rng.choice(len(X), self.n_clusters, replace=False)
        self.centroids = X[indices].copy()
        self.initial_centroids = self.centroids.copy()
        self.history = []

        for iteration in range(self.max_iter):
            distances = ((X[:, None] - self.centroids) ** 2).sum(axis=2)
            labels = distances.argmin(axis=1)
            updated = self.centroids.copy()

            for k in range(self.n_clusters):
                points = X[labels == k]
                if len(points):
                    updated[k] = points.mean(axis=0)

            shift = np.linalg.norm(updated - self.centroids)
            self.centroids = updated
            distances = ((X[:, None] - self.centroids) ** 2).sum(axis=2)
            self.history.append(float(distances.min(axis=1).sum()))

            if shift <= self.tol:
                break

        self.n_iter = iteration + 1
        self.labels = self.predict(X)
        self.inertia = self.history[-1]
        return self

    def predict(self, X):
        distances = ((np.asarray(X)[:, None] - self.centroids) ** 2).sum(axis=2)
        return distances.argmin(axis=1)
