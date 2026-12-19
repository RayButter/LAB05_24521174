from pathlib import Path

import numpy as np

from data import generate_data
from gmm import GaussianMixture
from kmeans import KMeans
from utils import match_labels, save_clusters


if __name__ == "__main__":
    output = Path(__file__).resolve().parent / "results"
    output.mkdir(exist_ok=True)
    X, y = generate_data(3)
    models = [GaussianMixture(random_state=seed).fit(X) for seed in range(5)]
    model = max(models, key=lambda fitted: fitted.history[-1])
    kmeans = KMeans(random_state=42).fit(X)
    accuracy, _ = match_labels(y, model.labels)
    baseline, _ = match_labels(y, kmeans.labels)
    save_clusters(X, y, model.labels, model.means, output / "gmm.png", "GMM with full covariance")
    np.savez(output / "gmm_parameters.npz", weights=model.weights, means=model.means, covariances=model.covariances)
    np.savetxt(output / "gmm_log_likelihood.csv", model.history, delimiter=",")
    print(f"GMM: mean log-likelihood={model.history[-1]:.6f}, iterations={model.n_iter}, converged={model.converged}")
    print(f"Matched accuracy: K-means={baseline:.4f}, GMM={accuracy:.4f}")
