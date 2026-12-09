"""Train the four Role 2 variants and export evaluation and demo artifacts."""

import argparse
import copy
import csv
import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits
from torch import nn

from .inference import N_CLASSES, GestureMLP, LandmarkPredictor

matplotlib.use("Agg")
from matplotlib import pyplot as plt

SPLITS = ("train", "val", "test")


@dataclass
class Split:
    x: np.ndarray
    y: np.ndarray
    ids: np.ndarray
    hand: np.ndarray

    def detected(self):
        return self.x[self.hand], self.y[self.hand]


def load_data(directory, kind):
    path = directory / f"landmarks_{kind}.npz"
    seen = set()
    result = {}
    with np.load(path, allow_pickle=False) as archive:
        for split in SPLITS:
            x, y, ids, hand = (archive[f"{field}_{split}"] for field in ("X", "y", "id", "hand"))
            x = x.astype(np.float32)
            if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
                raise ValueError(f"{path.name}/{split}: expected nonempty, finite feature matrix")
            if any(array.shape != (len(x),) for array in (y, ids, hand)):
                raise ValueError(f"{path.name}/{split}: metadata does not match feature rows")
            if not np.isin(y, np.arange(N_CLASSES)).all() or not np.isin(hand, [0, 1]).all():
                raise ValueError(f"{path.name}/{split}: invalid label or hand-detection flag")
            ids = ids.astype(str)
            if np.any(np.char.strip(ids) == "") or len(set(ids)) != len(ids) or seen.intersection(ids):
                raise ValueError(f"{path.name}/{split}: image IDs must be nonempty and unique")
            seen.update(ids)
            result[split] = Split(x, y.astype(int), ids, hand.astype(bool))
    if len({part.x.shape[1] for part in result.values()}) != 1:
        raise ValueError(f"{path.name}: feature widths differ across splits")
    return result


def align_raw(raw, normalized):
    for split in SPLITS:
        source, target = raw[split], normalized[split]
        rows = {image_id: row for row, image_id in enumerate(source.ids)}
        if rows.keys() != set(target.ids):
            raise ValueError(f"{split}: raw and normalized image IDs differ")
        order = [rows[image_id] for image_id in target.ids]
        if source.x.shape != target.x.shape:
            raise ValueError(f"{split}: raw and normalized feature shapes differ")
        if not np.array_equal(source.y[order], target.y) or not np.array_equal(
            source.hand[order], target.hand
        ):
            raise ValueError(f"{split}: raw and normalized metadata disagree")
        raw[split] = Split(source.x[order], target.y, target.ids, target.hand)


def scores(y, pred):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0)),
    }


def fit_knn(train, val):
    x_train, y_train = train.detected()
    x_val, y_val = val.detected()
    candidates = itertools.product(
        [k for k in (1, 3, 5, 9, 15) if k <= len(x_train)],
        ("euclidean", "manhattan", "cosine"),
        ("uniform", "distance"),
    )
    trials = []
    best_key = (-1.0, -1.0)
    for k, metric, weights in candidates:
        config = {"n_neighbors": k, "metric": metric, "weights": weights}
        estimator = KNeighborsClassifier(**config, algorithm="brute", n_jobs=1)
        estimator.fit(x_train, y_train)
        validation = scores(y_val, estimator.predict(x_val))
        trials.append({"settings": config, "validation_detected": validation})
        key = (validation["macro_f1"], validation["accuracy"])
        if key > best_key:
            best_key, best_model, best_trial = key, estimator, trials[-1]
    return best_model, best_trial, trials


def fit_mlp(train, val, epochs, patience, seed):
    x_train, y_train = map(torch.from_numpy, train.detected())
    x_val, y_val = map(torch.from_numpy, val.detected())
    counts = torch.bincount(y_train, minlength=N_CLASSES)
    weights = counts.clamp_min(1).float().reciprocal()
    weights /= weights[counts > 0].mean()
    validation_loss = nn.CrossEntropyLoss()
    trials = []
    best_key = (-1.0, -1.0, float("-inf"))
    settings = [
        ([64], 0.0, False, 0.003, False),
        ([128, 64], 0.2, False, 0.001, False),
        ([128, 64], 0.2, True, 0.001, False),
        ([128, 64], 0.2, True, 0.001, True),
    ]
    for hidden, dropout, batch_norm, lr, weighted in settings:
        torch.manual_seed(seed)
        architecture = dict(
            features=x_train.shape[1], hidden=hidden, dropout=dropout, batch_norm=batch_norm
        )
        model = GestureMLP(**architecture)
        objective = nn.CrossEntropyLoss(weight=weights if weighted else None)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        history = []
        trial_key = (-1.0, -1.0, float("-inf"))
        for epoch in range(1, epochs + 1):
            model.train()
            batches = list(torch.randperm(len(y_train)).split(64))
            if len(batches) > 1 and len(batches[-1]) == 1:
                batches[-2] = torch.cat((batches[-2], batches.pop()))
            for batch in batches:
                optimizer.zero_grad()
                loss = objective(model(x_train[batch]), y_train[batch])
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.inference_mode():
                train_logits = model(x_train)
                val_logits = model(x_val)
                validation = scores(y_val.numpy(), val_logits.argmax(1).numpy())
                row = {
                    "epoch": epoch,
                    "train_loss": validation_loss(train_logits, y_train).item(),
                    "val_loss": validation_loss(val_logits, y_val).item(),
                    "train_accuracy": (train_logits.argmax(1) == y_train).float().mean().item(),
                    "val_accuracy": validation["accuracy"],
                    "val_macro_f1": validation["macro_f1"],
                }
            history.append(row)
            key = (row["val_macro_f1"], row["val_accuracy"], -row["val_loss"])
            if key > trial_key:
                trial_key, best_epoch = key, epoch
                checkpoint = {
                    "architecture": architecture,
                    "state_dict": copy.deepcopy(model.state_dict()),
                }
            if epoch - best_epoch >= patience:
                break
        trial = {
            "architecture": architecture, "learning_rate": lr, "class_weighted": weighted,
            "best_epoch": best_epoch, "validation_detected": dict(
                macro_f1=trial_key[0], accuracy=trial_key[1], loss=-trial_key[2]
            ),
        }
        trials.append(trial)
        if trial_key > best_key:
            best_key = trial_key
            selected = (checkpoint, trial, history)
    return *selected, trials


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_predictions(output, name, predictor, data, *, splits=("val", "test")):
    rows = []
    summary = {}
    predictor.predict_proba(data["train"].x[data["train"].hand][0])
    for split in splits:
        part = data[split]
        predictions, timings = [], []
        for x, label, image_id, hand in zip(part.x, part.y, part.ids, part.hand):
            start = time.perf_counter_ns()
            probabilities = predictor.predict_proba(x, hand_detected=bool(hand))
            elapsed = (time.perf_counter_ns() - start) / 1_000_000
            predictions.append(probabilities.argmax())
            timings.append(elapsed)
            rows.append({
                "image_id": image_id, "split": split, "true_label": int(label),
                "hand_detected": int(hand),
                **{f"prob_{i}": f"{p:.9f}" for i, p in enumerate(probabilities)},
                "inference_ms": f"{elapsed:.6f}",
            })
        pred, ms = np.array(predictions), np.array(timings)
        summary[split] = {
            "all_frames": scores(part.y, pred),
            "detected_frames": scores(part.y[part.hand], pred[part.hand]) if part.hand.any() else None,
            "rows": len(pred),
            "detected_rows": int(part.hand.sum()),
            "mean_inference_ms": float(ms.mean()),
            "mean_detected_inference_ms": float(ms[part.hand].mean()) if part.hand.any() else None,
        }
    write_csv(output / f"preds_{name}.csv", rows)
    return summary


def plot_history(output, suffix, history, best_epoch, data_kind):
    write_csv(output / f"mlp_history{suffix}.csv", history)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for axis, metric in zip(axes, ("loss", "accuracy")):
        for split in ("train", "val"):
            axis.plot([row["epoch"] for row in history], [row[f"{split}_{metric}"] for row in history],
                      label="Training" if split == "train" else "Validation")
        axis.axvline(best_epoch, color="gray", linestyle="--", label="Selected epoch")
        axis.set(xlabel="Epoch", ylabel=metric.capitalize())
        axis.legend()
    kind = "Raw" if suffix else "Normalized"
    fig.suptitle(f"{kind} landmark MLP ({data_kind} data, detected hands)")
    fig.savefig(output / f"mlp_curves{suffix}.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--data-kind", required=True, choices=("synthetic", "real"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=441)
    args = parser.parse_args()
    if min(args.epochs, args.patience) < 1:
        parser.error("Epochs and patience must be positive.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Use a fresh output directory to keep previous runs intact.")
    norm, raw = (load_data(args.data_dir, kind) for kind in ("norm", "raw"))
    align_raw(raw, norm)
    if norm["train"].hand.sum() < 2 or norm["val"].hand.sum() == 0:
        parser.error("Need at least two detected training rows and one detected validation row.")
    missing = sorted(set(range(N_CLASSES)) - set(norm["train"].y[norm["train"].hand]))
    if missing:
        print(f"Classes absent from detected training rows: {missing}")
    if args.data_kind == "real" and any(np.char.startswith(part.ids, "mock_").any() for part in norm.values()):
        parser.error("The input contains mock fixture IDs. Use --data-kind synthetic.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    report = {"data_kind": args.data_kind, "seed": args.seed, "epochs": args.epochs,
              "patience": args.patience, "missing_detected_train_labels": missing, "models": {}}
    out = args.output_dir
    with threadpool_limits(limits=1):
        for suffix, data in (("", norm), ("_raw", raw)):
            knn, best, trials = fit_knn(data["train"], data["val"])
            joblib.dump(knn, out / f"knn_model{suffix}.joblib")
            report["models"][f"knn{suffix}"] = {"selected": best, "trials": trials}
            checkpoint, best, history, trials = fit_mlp(
                data["train"], data["val"], args.epochs, args.patience, args.seed
            )
            torch.save(checkpoint, out / f"mlp_model{suffix}.pt")
            plot_history(out, suffix, history, best["best_epoch"], args.data_kind)
            report["models"][f"mlp{suffix}"] = {"selected": best, "trials": trials}
        for name, model_report in report["models"].items():
            source = raw if name.endswith("_raw") else norm
            predictor = LandmarkPredictor.load(out, name)
            model_report["evaluation"] = export_predictions(out, name, predictor, source)
    ablation = []
    for name in ("knn", "mlp"):
        for split in ("val", "test"):
            for subset in ("all_frames", "detected_frames"):
                normalized = report["models"][name]["evaluation"][split][subset]
                unnormalized = report["models"][f"{name}_raw"]["evaluation"][split][subset]
                if normalized is None:
                    continue
                for metric in normalized:
                    ablation.append({
                        "data_kind": args.data_kind, "model": name, "split": split, "subset": subset,
                        "metric": metric, "raw": unnormalized[metric], "normalized": normalized[metric],
                        "normalized_minus_raw_pp": 100 * (normalized[metric] - unnormalized[metric]),
                    })
    write_csv(out / "normalization_ablation.csv", ablation)
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Completed {args.data_kind} run: {out}")


if __name__ == "__main__":
    main()
