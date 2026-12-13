# Role 3: Spatial-hand MobileNetV2

The selected model shares a MobileNetV2 backbone between masked full-frame and hand-crop RGB images, combining global features with a **2×2 hand feature layout** for eight-class classification.

Validation **93.33%**, test **94.58%**, size **9.34 MB**. Mean complete inference: **36.32 ms/image** on Mac GPU, including fresh hand localization. The user observed live improvement; no measured webcam accuracy is claimed. Full metrics and limitations: `results/RESULTS.md`.

## Handoff

- `cnn_model.pt` and `preds_cnn.csv` match this spatial checkpoint and all 2,995 validation/test images.
- Sync `model.py`, `inference.py` and `data.py`; old model factories cannot load `mobilenet_v2_dual_spatial`.
- Role 1's MediaPipe extractor/asset is required for masking/cropping. CNN classifies RGB; green preview dots and MLP outputs are not inputs.
- `results/audit/` contains validation/test confusion matrices and per-class metrics.
- `runs/`, `.torch/` and `logs/` remain local and ignored. The previous handoff is backed up in `runs/mobilenet_spatial_hand/previous_handoff/`.

## Inference

```python
from models_image.inference import CNNPredictor
cnn = CNNPredictor("models_image/cnn_model.pt")
probs = cnn.predict_bgr(frame_bgr)  # Original, unmirrored OpenCV frame
# Optional reuse: raw_landmarks=raw, hand_detected=found
```

The wrapper builds two 320px views and returns eight probabilities. Missing localization uses the full frame in both views. No demo-specific correction or MLP fallback is required; teammate demos can call this interface directly.

## Training

Existing training/validation data only; two fine-tuning epochs, selected epoch 1 by validation cross-entropy. Training adds appearance/pose changes, label-correct directional mirrors and train-only face composites. Settings, initialization/source hashes and checks are in `results/training_protocol.json`; training-only assets are not required for inference. Test images and collected real-world test photos were excluded from training and checkpoint selection.
