from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from models_landmark.inference import LandmarkPredictor
from models_landmark.train import Split, export_predictions

model_dir = Path(__file__).resolve().parent
output_dir = model_dir / "validation_predictions"
output_dir.mkdir(exist_ok=True)

torch.set_num_threads(1)
with threadpool_limits(limits=1):
    for landmark_kind, suffix in (("norm", ""), ("raw", "_raw")):
        with np.load(
            f"data_pipeline/landmarks_{landmark_kind}.npz", allow_pickle=False
        ) as archive:
            data = {
                split: Split(
                    archive[f"X_{split}"],
                    archive[f"y_{split}"],
                    archive[f"id_{split}"],
                    archive[f"hand_{split}"].astype(bool),
                )
                for split in ("train", "val")
            }

        for model in ("knn", "mlp"):
            name = model + suffix
            predictor = LandmarkPredictor.load(model_dir, name)
            results = export_predictions(
                output_dir, name, predictor, data, splits=("val",)
            )
            print(f"preds_{name}.csv: {results['val']['rows']} validation rows")