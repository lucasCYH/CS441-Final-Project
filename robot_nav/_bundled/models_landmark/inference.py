"""Load Role 2 artifacts and return probabilities in label order 0–7."""

from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn

N_CLASSES = 8
NO_GESTURE = 7


class GestureMLP(nn.Module):
    def __init__(self, features, hidden, dropout, batch_norm):
        super().__init__()
        layers = []
        for width in hidden:
            layers.append(nn.Linear(features, width))
            if batch_norm:
                layers.append(nn.BatchNorm1d(width))
            layers.extend((nn.ReLU(), nn.Dropout(dropout)))
            features = width
        layers.append(nn.Linear(features, N_CLASSES))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class LandmarkPredictor:
    def __init__(self, kind, model, features):
        self.kind = kind
        self.model = model
        self.features = features

    @classmethod
    def load(cls, artifact_dir, model="knn"):
        """Use a normalized model by default. Load only trusted artifacts."""
        directory = Path(artifact_dir)
        if model in ("knn", "knn_raw"):
            suffix = "_raw" if model.endswith("_raw") else ""
            estimator = joblib.load(directory / f"knn_model{suffix}.joblib")
            return cls("knn", estimator, estimator.n_features_in_)
        if model in ("mlp", "mlp_raw"):
            suffix = "_raw" if model.endswith("_raw") else ""
            checkpoint = torch.load(
                directory / f"mlp_model{suffix}.pt", map_location="cpu", weights_only=True
            )
            network = GestureMLP(**checkpoint["architecture"])
            network.load_state_dict(checkpoint["state_dict"])
            return cls("mlp", network.eval(), checkpoint["architecture"]["features"])
        raise ValueError(f"Unknown model: {model}")

    def predict_proba(self, norm_vec, *, hand_detected=True):
        """Return one length-eight vector. Raw models expect a raw vector."""
        if not hand_detected:
            probabilities = np.zeros(N_CLASSES)
            probabilities[NO_GESTURE] = 1.0
            return probabilities

        vector = np.asarray(norm_vec, dtype=np.float32)
        if vector.shape != (self.features,) or not np.isfinite(vector).all():
            raise ValueError(f"Expected a finite vector with {self.features} features")
        if self.kind == "knn":
            probabilities = np.zeros(N_CLASSES)
            probabilities[self.model.classes_] = self.model.predict_proba(vector[None, :])[0]
            return probabilities
        with torch.inference_mode():
            logits = self.model(torch.from_numpy(vector[None, :]))
            return logits.softmax(dim=1)[0].numpy()
