import numpy as np

from kmeans import KMeans


class GaussianMixture:
    def __init__(self, n_components=3, max_iter=300, tol=1e-6, reg_covar=1e-6, random_state=42):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.random_state = random_state

    def _estimate(self, X):
        n, d = X.shape
        log_prob = np.empty((n, self.n_components))

        for k in range(self.n_components):
            chol = np.linalg.cholesky(self.covariances[k])
            centered = np.linalg.solve(chol, (X - self.means[k]).T).T
            log_det = 2 * np.log(np.diag(chol)).sum()
            log_prob[:, k] = np.log(self.weights[k]) - 0.5 * (
                d * np.log(2 * np.pi) + log_det + (centered ** 2).sum(axis=1)
            )

        maximum = log_prob.max(axis=1, keepdims=True)
        log_total = maximum + np.log(np.exp(log_prob - maximum).sum(axis=1, keepdims=True))
        responsibilities = np.exp(log_prob - log_total)
        return responsibilities, log_total[:, 0]

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n, d = X.shape
        initial = KMeans(self.n_components, random_state=self.random_state).fit(X)
        self.means = initial.centroids.copy()
        counts = np.bincount(initial.labels, minlength=self.n_components)
        self.weights = np.maximum(counts, 1) / np.maximum(counts, 1).sum()
        global_cov = (X - X.mean(axis=0)).T @ (X - X.mean(axis=0)) / n
        self.covariances = np.empty((self.n_components, d, d))

        for k in range(self.n_components):
            points = X[initial.labels == k]
            centered = points - self.means[k]
            cov = centered.T @ centered / len(points) if len(points) > d else global_cov
            self.covariances[k] = cov + self.reg_covar * np.eye(d)

        self.history = [float(self._estimate(X)[1].mean())]
        self.converged = False

        for iteration in range(self.max_iter):
            responsibilities, _ = self._estimate(X)
            counts = np.maximum(responsibilities.sum(axis=0), 1e-12)
            self.weights = counts / counts.sum()
            self.means = responsibilities.T @ X / counts[:, None]

            for k in range(self.n_components):
                centered = X - self.means[k]
                cov = (centered * responsibilities[:, k, None]).T @ centered / counts[k]
                self.covariances[k] = cov + self.reg_covar * np.eye(d)

            likelihood = float(self._estimate(X)[1].mean())
            self.history.append(likelihood)
            if abs(self.history[-1] - self.history[-2]) <= self.tol:
                self.converged = True
                break

        self.n_iter = iteration + 1
        self.labels = self.predict(X)
        return self

    def predict_proba(self, X):
        return self._estimate(np.asarray(X, dtype=float))[0]

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def score_samples(self, X):
        return self._estimate(np.asarray(X, dtype=float))[1]
