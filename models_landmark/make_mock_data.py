"""Create synthetic fixtures with the Role 1 NPZ schema."""

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", default=441, type=int)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = [args.output_dir / f"landmarks_{kind}.npz" for kind in ("raw", "norm")]
    if any(path.exists() for path in paths):
        parser.error("Refusing to overwrite an existing landmark file. Use a fresh directory.")

    rng = np.random.default_rng(args.seed)
    prototypes = rng.normal(0, 0.40, (8, 21, 3))
    raw, normalized = {}, {}
    for split, per_class in (("train", 32), ("val", 12), ("test", 12)):
        labels = np.repeat(np.arange(8), per_class)
        count = len(labels)
        detected = np.ones(count, dtype=np.uint8)
        detected[7 * per_class : 7 * per_class + per_class // 3] = 0
        detected[rng.choice(7 * per_class, size=2, replace=False)] = 0
        points = prototypes[labels] + rng.normal(0, 0.25, (count, 21, 3))
        points -= points[:, :1, :].copy()
        scale = rng.uniform(0.03, 0.32, (count, 1, 1))
        offset = rng.uniform(-0.5, 1.0, (count, 1, 3))
        absolute = offset + points * scale
        span = np.linalg.norm(points, axis=2).max(axis=1)
        centered = points / span[:, None, None]
        absolute[detected == 0] = 0
        centered[detected == 0] = 0
        ids = np.array([f"mock_{split}_{index:04d}" for index in range(count)])
        for dataset, features in ((raw, absolute), (normalized, centered)):
            dataset[f"X_{split}"] = features.reshape(count, -1).astype(np.float32)
            dataset[f"y_{split}"] = labels
            dataset[f"id_{split}"] = ids
            dataset[f"hand_{split}"] = detected
    for path, dataset in zip(paths, (raw, normalized)):
        np.savez_compressed(path, **dataset)
        print(path)


if __name__ == "__main__":
    main()
