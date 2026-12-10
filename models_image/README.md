# Role 3: Image-Based Gesture Recognition

MobileNetV2 classifier for the eight gesture classes in `config/labels.json`.

## Results

- Dataset: 5,305 train / 1,335 validation / 1,660 test images; subject-disjoint splits.
- Selected model: 320px refinement of the original 224px baseline, epoch 9; selected by validation loss.
- Accuracy: **94.31% validation / 96.39% test**, up from 90.56% / 92.35%.
- Model size: **9.17 MB**. Mean latency: **13.01 ms/image** on Mac GPU, including image loading and preprocessing (baseline: 9.53 ms).
- Artificial stress tests: **95.66%** at half brightness; **92.41%** at 65% image scale.

The refinement uses learning rate 0.00003, dropout 0.4, label smoothing 0.1, and a plateau learning-rate scheduler. Training loss is smoothed; validation loss remains ordinary cross-entropy. Five configurations were compared before exporting the selected model's test predictions.

## Files

| File / folder | Purpose |
| --- | --- |
| `cnn_model.pt` | Final improved model for Role 4 |
| `preds_cnn.csv` | Validation/test probabilities and latency for Role 4 |
| `results/RESULTS.md` | Detailed results and report section |
| `results/improvement_comparison.csv` | Baseline versus improved model metrics |
| `results/` | Learning curves, errors, robustness results, and experiment records |
| `train.py`, `select_model.py` | Train and select checkpoints using validation loss |
| `inference.py`, `report.py` | Predict new images; export predictions and analysis |
| `data.py`, `model.py` | Preprocessing, augmentation, and architecture |
| `write_results.py` | Regenerate a metrics summary |
| `runs/`, `.torch/`, `logs/` | Local checkpoints, cache, and logs; retained and ignored by Git |

Commit the code, final model, prediction CSV, and `results/`. Dataset images stay out of Git. The original model, predictions, and results remain in `runs/final_backup/`; no previous experiment was deleted.

## Inference

Run from the repository root:

```python
from models_image.inference import CNNPredictor

predictor = CNNPredictor("models_image/cnn_model.pt")
probabilities = predictor.predict_proba("path/to/image.jpg")
```

Accepts an image path or RGB PIL image; returns eight probabilities in label order 0–7. Role 4 handles confidence thresholds and robot control using the updated CSV.

## Training

Requires the shared `requirements.txt` environment and dataset images. Reproduce the two stages below using new output directories to preserve existing checkpoints:

```bash
python check_env.py --role 3
python -m models_image.train --epochs 20 --patience 5 --output models_image/runs/baseline224 --skip-export
python -m models_image.train --init-checkpoint models_image/runs/baseline224/cnn_model.pt --output models_image/runs/new_refine320 --image-size 320 --epochs 10 --patience 4 --lr 0.00003 --dropout 0.4 --label-smoothing 0.1 --reduce-lr --skip-export
```

Training uses orientation-safe augmentation with no horizontal flips. All lighting/background tags are `normal/plain`; artificial stress tests do not establish real-world scene robustness. The supplied `docs/examples/0_stop.jpg` is a known regression (baseline: stop; improved: class 7); see the report.
