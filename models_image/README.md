# Role 3: MobileNetV2 Gesture Recognition

Full-frame RGB MobileNetV2, 320px, eight classes from `config/labels.json`. This is the user-selected consistency-trained version; no ResNet or hand cropping is used by this checkpoint.

Validation **94.91%**, test **96.02%**, size **9.17 MB**, mean inference **13.80 ms/image** on Mac GPU. Some robustness checks improve, while changed-background accuracy and test accuracy slightly regress. Live-camera accuracy has not been quantified. See `results/RESULTS.md` for the complete comparison and limitations.

## Handoff

- `cnn_model.pt`: selected model.
- `preds_cnn.csv`: matching 2,995 validation/test predictions for Role 4.
- `inference.py`, `model.py`, `data.py`: use the repository's inference code with the weights.
- `results/`: matching curves, errors, protocol and six validation/test audit files.
- `runs/`, `.torch/`, `logs/`: local backups, caches and experiments; ignored by Git and retained.

## Inference and demo

```python
from models_image.inference import CNNPredictor
cnn = CNNPredictor("models_image/cnn_model.pt")
probs = cnn.predict_bgr(frame_bgr)  # Original, unmirrored OpenCV frame
label = int(probs.argmax())
```

The wrapper handles RGB conversion, aspect-ratio-preserving padding, normalization and softmax. PIL RGB images and paths can use `predict_proba`. Keep input unmirrored; mirror only the display.

```bash
python eval_and_robot/demo.py --model cnn
```

Gesture is the unmodified CNN argmax. The command gate separately uses hand presence, a 0.37 threshold, three-frame confirmation and immediate accepted STOP. No MLP fallback or directional overrides are used. Press **I** to view the actual CNN input; `--diagnostic` disables commands. No camera images are saved.

## Training

The same MobileNetV2 is fine-tuned with original/composite pairs, supervised classification plus feature consistency, and train-only lighting/grayscale/blur augmentation. BatchNorm statistics are frozen; no horizontal flips are used. Existing landmarks seed training-only masks, so inference needs no landmark model. Settings and source hashes are recorded in `results/training_protocol.json`; original weights and code snapshots remain in the local run folder.
