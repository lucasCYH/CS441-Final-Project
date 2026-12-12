# Role 3: Dual-view MobileNetV2

The selected model shares one MobileNetV2 backbone between full-frame and localized-hand RGB images, then learns feature fusion for the eight classes in `config/labels.json`. No ResNet or MLP classifier is used.

Validation **95.51%**, test **96.87%**, size **9.21 MB**. Mean complete inference: **34.07 ms/image** on Mac GPU, including fresh hand localization. Webcam improvement is qualitative, not a measured accuracy. NO/OTHER validation recall regresses; see `results/RESULTS.md` for full comparisons.

## Handoff

- `cnn_model.pt`, `preds_cnn.csv`: matching model and 2,995 validation/test predictions.
- Sync `inference.py`, `model.py`, `data.py` with the weights; an old single-view model definition is incompatible.
- Role 1's MediaPipe extractor and hand-model asset are required for cropping. Coordinates locate the hand; CNN RGB features determine the gesture.
- `results/audit/`: six validation/test confusion-matrix and per-class metric files.
- `runs/`, `.torch/`, `logs/`: retained local experiments, backups and caches, ignored by Git.

## Inference and demo

```python
from models_image.inference import CNNPredictor
cnn = CNNPredictor("models_image/cnn_model.pt")
probs = cnn.predict_bgr(frame_bgr)  # Original, unmirrored OpenCV frame
label = int(probs.argmax())
# Reuse an existing localization to avoid detecting twice:
# probs = cnn.predict_bgr(frame_bgr, raw_landmarks=raw, hand_detected=found)
```

The wrapper builds both 320px views, normalizes them and returns eight softmax probabilities. It also accepts RGB PIL images/paths via `predict_proba`. When no hand is located, both views use the full image.

```bash
python eval_and_robot/demo.py --model cnn
```

The demo defaults to MLP unless CNN is selected. Press **I** to inspect actual full/hand input. Gesture is CNN argmax; command safety separately uses hand presence, confidence 0.37, three-frame confirmation and immediate accepted STOP. No camera images are saved.

Optional `--compare-mlp` displays MLP predictions and hand landmarks for diagnosis on the same frame. Commands continue to use CNN predictions only.

## Training

Existing train/val images and landmark annotations only. Six epochs of orientation-safe, appearance-augmented two-view training; frozen BatchNorm; selected epoch 4 by validation class cross-entropy. Test images and newly collected real-world test photos were excluded from tuning. Exact settings and hashes are in `results/training_protocol.json`. Baseline-equivalent initialization, fusion gradients, wrapper preprocessing and fresh-detection validation passed. The previous complete handoff remains in `runs/mobilenet_dual_view/previous_handoff/`.

## Local background-suppression experiment

`runs/mobilenet_background_suppressed/selected/cnn_model.pt` is an opt-in candidate using a padded hand mask in both views. Original validation regresses 95.51%→92.81%; a synthetic fixed-landmark background-replacement check improves 83.45%→92.81%. This does not establish real-room accuracy. The formal checkpoint/CSV are unchanged. It requires the updated preprocessing code; inspect its input with I before judging live behavior.

`runs/mobilenet_anatomical_mask/cnn_model.pt` instead masks the palm and individual fingers to reduce background between fingers. Validation is 93.03% with cached landmarks, 92.96% with fresh detection; face-overlap performance still needs live testing. Both masks approximate the hand using landmarks and can retain background or remove hand edges.

`runs/mobilenet_hand_rotation/cnn_model.pt` adds training-only face composites, label-correct mirrors and ±30° rotations. Fresh validation is 92.43%; a fixed +30° check improves LEFT 38/40→40/40 and RIGHT 27/40→40/40. This is a classifier stress check, not webcam accuracy; FORWARD/SLOW_DOWN regress. The formal handoff remains unchanged.

`runs/mobilenet_spatial_hand/cnn_model.pt` is a MobileNetV2 candidate retaining a 2×2 hand feature layout. Fresh validation improves 92.43%→93.33% versus the rotation candidate; controlled RIGHT cases improve 356/360→360/360 (40 source images × 9 transforms, not webcam accuracy). It requires the updated model factory; BACKWARD recall slightly regresses. Formal artifacts remain unchanged pending live comparison.
