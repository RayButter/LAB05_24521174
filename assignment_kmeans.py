import csv
from pathlib import Path

import numpy as np

from data import generate_data
from kmeans import KMeans
from utils import match_labels, save_clusters


if __name__ == "__main__":
    output = Path(__file__).resolve().parent / "results"
    output.mkdir(exist_ok=True)
    rows = []

    for case in [1, 2, 3]:
        X, y = generate_data(case)
        models = [KMeans(random_state=seed).fit(X) for seed in range(20)]
        best_seed = min(range(20), key=lambda seed: models[seed].inertia)

        for seed, model in enumerate(models):
            accuracy, recalls = match_labels(y, model.labels)
            rows.append([case, seed, model.inertia, model.n_iter, accuracy, *recalls])

        best = models[best_seed]
        accuracy, recalls = match_labels(y, best.labels)
        save_clusters(X, y, best.labels, best.centroids, output / f"kmeans_{case}.png", f"K-means case {case}")
        np.savez(output / f"toy_{case}.npz", X=X, y=y)
        print(f"Case {case}: N={len(X)}, best seed={best_seed}, SSE={best.inertia:.3f}, matched accuracy={accuracy:.4f}")

    with (output / "kmeans_runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "seed", "sse", "iterations", "matched_accuracy", "recall_0", "recall_1", "recall_2"])
        writer.writerows(rows)
