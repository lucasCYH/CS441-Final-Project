# Role 3: Image-Based Gesture Recognition

MobileNetV2 classifier for the eight gesture classes in `config/labels.json`.

## Results

- Dataset: 5,305 train / 1,335 validation / 1,660 test images; subject-disjoint splits.
- Selected model: fine-tuned MobileNetV2, learning rate 0.0003, epoch 5; selected by validation loss.
- Accuracy: **90.56% validation / 92.35% test**.
- Model size: **9.17 MB**. Mean latency: **9.53 ms/image** on Mac GPU, including preprocessing and image loading.
- Artificial stress tests: **91.87%** at half brightness; **85.66%** at 65% image scale.

## Files

| File / folder | Purpose |
| --- | --- |
| `cnn_model.pt` | Final model for Role 4 |
| `preds_cnn.csv` | Validation/test probabilities and latency for Role 4 |
| `results/RESULTS.md` | Detailed results and report section |
| `results/` | Learning curves, error cases, robustness results, and experiment records |
| `train.py`, `select_model.py` | Train and select checkpoints using validation loss |
| `inference.py`, `report.py` | Predict new images; export predictions and analysis |
| `data.py`, `model.py` | Preprocessing, augmentation, and model architecture |
| `write_results.py`, `tests/` | Regenerate a metrics summary; verify the workflow |
| `runs/`, `.torch/`, `logs/` | Local checkpoints, weight cache, and logs; retained and ignored by Git |

Commit the code, tests, final model, prediction CSV, and `results/`. Keep local assets and dataset images out of Git.

## Inference

Run from the repository root:

```python
from models_image.inference import CNNPredictor

predictor = CNNPredictor("models_image/cnn_model.pt")
probabilities = predictor.predict_proba("path/to/image.jpg")
```

Accepts an image path or RGB PIL image; returns eight probabilities in label order 0–7. Role 4 handles confidence thresholds and robot control.

## Training and tests

Requires the shared `requirements.txt` environment and dataset images. Use a new run directory to preserve existing checkpoints.

```bash
python check_env.py --role 3
python -m models_image.train --epochs 20 --patience 5 --output models_image/runs/new_run --skip-export
python -m unittest discover -s models_image/tests -v
```

Training uses orientation-safe augmentation with no horizontal flips. The selected model does not reach 98% unthresholded test accuracy. All lighting/background tags are `normal/plain`; artificial stress tests do not establish real-world scene robustness.
