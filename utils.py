from itertools import permutations
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def match_labels(y_true, y_pred, n_clusters=3):
    best_accuracy = -1
    best_labels = None

    for mapping in permutations(range(n_clusters)):
        aligned = np.asarray(mapping)[y_pred]
        accuracy = np.mean(aligned == y_true)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_labels = aligned

    recalls = [np.mean(best_labels[y_true == k] == k) for k in range(n_clusters)]
    return float(best_accuracy), np.asarray(recalls)


def save_clusters(X, y, labels, centers, path, title):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].scatter(X[:, 0], X[:, 1], c=y, s=8, cmap="tab10", vmin=0, vmax=9)
    axes[0].set_title("Gaussian source labels")
    axes[1].scatter(X[:, 0], X[:, 1], c=labels, s=8, cmap="tab10", vmin=0, vmax=9)
    axes[1].scatter(centers[:, 0], centers[:, 1], c="black", marker="X", s=90)
    axes[1].set_title(title)
    for ax in axes:
        ax.set(xlabel="x1", ylabel="x2", aspect="equal")
    fig.savefig(path, dpi=150)
    plt.close(fig)
