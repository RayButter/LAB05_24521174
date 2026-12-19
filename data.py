import numpy as np


def generate_data(case=1, random_state=42):
    rng = np.random.default_rng(random_state)
    means = [(2, 2), (8, 3), (3, 6)]
    sizes = [1200, 200, 1000] if case == 2 else [200, 200, 200]
    covariances = [np.eye(2), np.eye(2), np.diag([10, 1]) if case == 3 else np.eye(2)]
    X = np.vstack([rng.multivariate_normal(mean, cov, size) for mean, cov, size in zip(means, covariances, sizes)])
    y = np.repeat(np.arange(3), sizes)
    order = rng.permutation(len(X))
    return X[order], y[order]
