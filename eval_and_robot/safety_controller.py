
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent.parent
output_dir = root / "eval_and_robot" / "results"
output_dir.mkdir(exist_ok=True)

prob_cols = [f"prob_{i}" for i in range(8)]

models = {
    "KNN": root / "models_landmark/validation_predictions/preds_knn.csv",
    "MLP": root / "models_landmark/validation_predictions/preds_mlp.csv",
    "CNN": root / "models_image/preds_cnn.csv"
}


def safety_check(probs, hand_detected, threshold):
    prediction = int(np.argmax(probs))
    confidence = float(np.max(probs))

    if not hand_detected:
        return None

    if prediction == 7:
        return None

    if confidence < threshold:
        return None

    return prediction


def evaluate_threshold(data, threshold):
    y_true = data["true_label"].to_numpy()
    probs = data[prob_cols].to_numpy()
    hand = data["hand_detected"].to_numpy()

    y_pred = probs.argmax(axis=1)
    confidence = probs.max(axis=1)

    accepted = (
        (confidence >= threshold)
        & (hand == 1)
        & (y_pred != 7)
    )

    if accepted.sum() > 0:
        accepted_accuracy = (
            y_pred[accepted] == y_true[accepted]
        ).mean()
    else:
        accepted_accuracy = np.nan

    coverage = accepted.mean()

    negative = y_true == 7

    if negative.sum() > 0:
        false_command_rate = accepted[negative].mean()
    else:
        false_command_rate = np.nan

    return {
        "threshold": threshold,
        "accepted_accuracy": accepted_accuracy,
        "coverage": coverage,
        "rejection_rate": 1 - coverage,
        "false_command_rate": false_command_rate,
        "accepted_count": accepted.sum()
    }


def sweep_thresholds(name, path):
    data = pd.read_csv(path)
    data = data[data["split"] == "val"]

    results = []

    for threshold in np.linspace(0, 1, 101):
        result = evaluate_threshold(data, threshold)
        results.append(result)

    results = pd.DataFrame(results)

    results.to_csv(
        output_dir / f"{name}_threshold_results.csv",
        index=False
    )

    valid = results[results["accepted_accuracy"] >= 0.98]

    if len(valid) > 0:
        best = valid.sort_values(
            ["coverage", "false_command_rate", "threshold"],
            ascending=[False, True, True]
        ).iloc[0]

        target_met = True

    else:
        best = results.dropna(
            subset=["accepted_accuracy"]
        ).sort_values(
            ["accepted_accuracy", "coverage"],
            ascending=[False, False]
        ).iloc[0]

        target_met = False

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(
        results["threshold"],
        results["accepted_accuracy"],
        label="Accepted Accuracy"
    )

    ax.plot(
        results["threshold"],
        results["coverage"],
        label="Coverage"
    )

    ax.plot(
        results["threshold"],
        results["false_command_rate"],
        label="False Command Rate"
    )

    ax.axhline(0.98, linestyle="--", label="98% Target")
    ax.axvline(best["threshold"], linestyle=":")

    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Score")
    ax.set_title(f"{name} - Confidence Threshold Analysis")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        output_dir / f"{name}_threshold_analysis.png",
        dpi=150
    )

    plt.close(fig)

    return {
        "model": name,
        **best.to_dict(),
        "target_met": target_met
    }


if __name__ == "__main__":
    summary = []

    for name, path in models.items():
        result = sweep_thresholds(name, path)
        summary.append(result)

    summary = pd.DataFrame(summary)

    summary.to_csv(
        output_dir / "threshold_comparison.csv",
        index=False
    )

    print(summary.to_string(index=False))
