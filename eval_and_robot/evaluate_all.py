
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

root = Path(__file__).resolve().parent.parent
output_dir = root / "eval_and_robot" / "results"
output_dir.mkdir(exist_ok=True)

with open(root / "config/labels.json") as f:
    labels = json.load(f)

class_names = [labels[str(i)]["name"] for i in range(8)]
prob_cols = [f"prob_{i}" for i in range(8)]

models = {
    "KNN": root / "models_landmark/validation_predictions/preds_knn.csv",
    "MLP": root / "models_landmark/validation_predictions/preds_mlp.csv",
    "CNN": root / "models_image/preds_cnn.csv"
}


def evaluate(name, path):
    data = pd.read_csv(path)
    data = data[data["split"] == "val"]

    y_true = data["true_label"].to_numpy()
    y_pred = data[prob_cols].to_numpy().argmax(axis=1)

    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true, y_pred,
        labels=list(range(8)),
        average="macro",
        zero_division=0
    )

    negative = y_true == 7
    false_command_rate = (
        (y_pred[negative] != 7).mean()
        if negative.any() else float("nan")
    )

    latency = data["inference_ms"].mean()

    report = classification_report(
        y_true, y_pred,
        labels=list(range(8)),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).T.to_csv(
        output_dir / f"{name}_report.csv"
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=list(range(8)),
        display_labels=class_names,
        xticks_rotation=45,
        cmap="Blues",
        ax=ax
    )

    ax.set_title(f"{name} - Validation Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_dir / f"{name}_confusion.png", dpi=150)
    plt.close(fig)

    return {
        "model": name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "false_command_rate": false_command_rate,
        "latency_ms": latency
    }


results = []

for name, path in models.items():
    result = evaluate(name, path)
    results.append(result)

summary = pd.DataFrame(results)

summary.to_csv(
    output_dir / "model_comparison.csv",
    index=False
)

print(summary.to_string(index=False))
