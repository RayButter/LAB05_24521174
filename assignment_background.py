import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from gmm import GaussianMixture


def remove_background(image, n_components=3, random_state=42):
    rgb = np.asarray(image.convert("RGB"), dtype=float) / 255.0
    height, width, _ = rgb.shape
    pixels = rgb.reshape(-1, 3)
    rng = np.random.default_rng(random_state)
    indices = rng.choice(len(pixels), min(6000, len(pixels)), replace=False)
    models = [
        GaussianMixture(n_components, max_iter=150, tol=1e-5, reg_covar=1e-4, random_state=random_state + seed).fit(pixels[indices])
        for seed in range(5)
    ]
    model = max(models, key=lambda fitted: fitted.history[-1])
    labels = np.concatenate([model.predict(pixels[start:start + 20000]) for start in range(0, len(pixels), 20000)])
    labels = labels.reshape(height, width)
    border_mask = np.zeros((height, width), dtype=bool)
    border_mask[[0, -1], :] = True
    border_mask[:, [0, -1]] = True
    background = np.bincount(labels[border_mask], minlength=n_components).argmax()
    foreground = labels != background
    rgba = np.dstack((np.asarray(image.convert("RGB")), foreground.astype(np.uint8) * 255))
    return Image.fromarray(rgba), Image.fromarray(foreground.astype(np.uint8) * 255), model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=str(Path(__file__).resolve().parent / "data" / "example.png"))
    parser.add_argument("--components", type=int, default=3)
    args = parser.parse_args()
    output = Path(__file__).resolve().parent / "results"
    output.mkdir(exist_ok=True)

    with Image.open(args.image) as source:
        image = source.convert("RGB")
        image.thumbnail((512, 512))

    cutout, mask, model = remove_background(image, args.components)
    image.save(output / "input.png")
    cutout.save(output / "foreground.png")
    mask.save(output / "mask.png")
    print(f"Image: {image.width}x{image.height}, GMM components={args.components}, converged={model.converged}")
