import argparse
import json
from pathlib import Path
from pprint import pprint

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from models_landmark.train import Split, fit_mlp, plot_history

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

torch.set_num_threads(1)
with threadpool_limits(limits=1):
    checkpoint, best, history, trials = fit_mlp(
        train, val, epochs=60, patience=10, seed=441
    )

output_dir = Path(__file__).resolve().parent
torch.save(checkpoint, output_dir / f"mlp_model{suffix}.pt")
plot_history(output_dir, suffix, history, best["best_epoch"], "real validation")
(output_dir / f"mlp_validation{suffix}.json").write_text(
    json.dumps({"selected": best, "trials": trials}, indent=2) + "\n",
    encoding="utf-8",
)
pprint(best)