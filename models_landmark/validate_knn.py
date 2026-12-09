import argparse
import json
from pathlib import Path

import joblib
from pprint import pprint

import numpy as np
from threadpoolctl import threadpool_limits

from models_landmark.train import Split, fit_knn

parser = argparse.ArgumentParser()
parser.add_argument("--raw", action="store_true")
args = parser.parse_args()

landmark_kind = "raw" if args.raw else "norm"
suffix = "_raw" if args.raw else ""

with np.load(f"data_pipeline/landmarks_{landmark_kind}.npz", allow_pickle=False) as data:
    train, val = [
        Split(data[f"X_{s}"], data[f"y_{s}"], data[f"id_{s}"],
              data[f"hand_{s}"].astype(bool))
        for s in ("train", "val")
    ]

with threadpool_limits(limits=1):
    model, best, trials = fit_knn(train, val)

output_dir = Path(__file__).resolve().parent
joblib.dump(model, output_dir / f"knn_model{suffix}.joblib")
(output_dir / f"knn_validation{suffix}.json").write_text(
    json.dumps({"selected": best, "trials": trials}, indent=2) + "\n",
    encoding="utf-8",
)

print(f"Tried {len(trials)} settings. Best result:")
pprint(best)