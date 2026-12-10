# Role 3: Image-Based End-to-End Model

## Architecture and selection

The final model is an eight-class ImageNet-pretrained MobileNetV2. We first trained the 224px baseline, then compared two refinements using validation data only. A 224px refinement with fixed BatchNorm statistics did not improve validation loss. The selected 320px refinement continued from the original baseline checkpoint with learning rate 0.00003, dropout 0.4, training label smoothing 0.1, AdamW weight decay 0.0001, batch size 32, and seed 42. BatchNorm statistics remained trainable in the 320px run. A plateau scheduler halves the learning rate after two epochs without validation-loss improvement.

The selected refinement checkpoint is epoch 9: validation loss 0.2426, validation accuracy 94.31%. Validation uses ordinary cross-entropy without smoothing. Training loss uses label smoothing, so its absolute value is not directly comparable with validation loss.

All five configurations and their original/refinement histories are retained in `tuning_summary.csv`, `selection.json`, and `experiment_histories/`. Test predictions were exported after locking the validation-based selection. These are comparisons of complete configurations; gains cannot be attributed to a single change.

## Data and preprocessing

The dataset contains 5,305 training, 1,335 validation, and 1,660 test images, with pairwise subject-disjoint splits. Images are EXIF-corrected, converted to RGB, padded to a square without aspect-ratio distortion, resized to 320×320, and normalized with ImageNet statistics. Training uses ±10° rotation, translation up to 4%, scale 0.9–1.05, brightness/contrast jitter, and mild random erasing. No horizontal flips or rotation normalization are used.

## Baseline and final results

| Metric | Original baseline | Improved model |
| --- | ---: | ---: |
| val_accuracy (percent) | 90.56 | 94.31 |
| val_negative_recall (percent) | 79.89 | 87.50 |
| test_accuracy (percent) | 92.35 | 96.39 |
| test_negative_recall (percent) | 83.46 | 92.31 |
| mean_inference_ms (ms) | 9.53 | 13.01 |
| model_size_mb (MB) | 9.17 | 9.17 |

Model size is checkpoint file size in decimal MB. Latency was measured on the same Mac GPU (`mps`) with image decoding, preprocessing, transfer, forward pass and softmax included; one warmup was excluded. Wall-clock timings can vary with system load. Higher resolution increases computation.

`cnn_model.pt` and `preds_cnn.csv` are the Role 4 handoff. The CSV contains all 2,995 validation/test images, eight probabilities in label order 0–7, `hand_detected=1`, and per-image latency.

## Image-domain errors and robustness

Representative errors are shown in `representative_errors.png`; all mistakes and metadata are listed in `error_cases.csv`. The table above includes negative-class recall: how often class 7 is correctly rejected by classification, before any Role 4 confidence threshold.

Visual inspection shows remaining hard-negative confusions: close two-finger poses (`img_06506`, `img_06538`) resemble the forward command, and four-finger poses (`img_08044`, `img_08061`) resemble an open-palm stop. A dim example (`img_06868`) and a small-hand full-body example (`img_07104`) also remain misclassified. These are qualitative observations, not evidence that lighting or background caused each error.

All manifest rows are tagged `normal/plain`, so quantitative real dim-light and cluttered-background subgroup comparisons are unavailable. Fixed artificial test perturbations provide a limited sensitivity check:

| Condition | Images | Accuracy |
| --- | ---: | ---: |
| dim_0.5 | 1660 | 95.66% |
| original | 1660 | 96.39% |
| scale_0.65 | 1660 | 92.41% |

Half-brightness and whole-image shrinking do not establish real-world lighting, clutter, occlusion, or camera-distance robustness. The scale test shrinks the entire image to 65% onto neutral padding.

Most frequent test confusions:

- no_or_other_gesture → stop: 11 images.
- forward → no_or_other_gesture: 9 images.
- speed_up → no_or_other_gesture: 7 images.
- forward → backward: 5 images.
- backward → forward: 5 images.

These are unthresholded eight-class classification results. Confidence thresholding, cross-model metrics and robot control belong to Role 4.

A separate check of the supplied `docs/examples/0_stop.jpg` thumbnail is a known regression: the baseline predicts stop, while the improved model predicts class 7 (no_or_other_gesture). This image was not used to select the refinement. Aggregate improvement does not guarantee better predictions on every individual input.

## Reproducibility

Manifest SHA-256: `207cbcb7cefa70b418e32cb35d9589fa39d66f733de4aa7fe300da0cec373170`.

Initial checkpoint SHA-256: `4b14d204f1cecf621cde72bf46adb5b6f90a23416cd7d833c89ea842e6043390`.

The checkpoint stores the selected epoch, image size, labels and full training configuration. Original baseline weights, predictions, report and figures remain in the ignored local `runs/final_backup/`; all experiment checkpoints and logs are retained. Package versions are recorded in `environment.json`. Seeds do not guarantee identical results on different accelerators.
