# MobileNetV2 Results

The user selected the full-frame 320px MobileNetV2 consistency-trained model for handoff. `cnn_model.pt`, `preds_cnn.csv` and every active evaluation file correspond to checkpoint SHA-256 `ef7d31f9d1d3f398c324799ad885c786f867522c4b43b725f26bc8d04ec88813`. This is the same MobileNetV2 architecture and state layout as the previous model, with no ResNet, crop/localizer, MLP fallback, or class-specific prediction override at inference.

## Selected model and evaluation

| Metric | Previous model | Current model |
| --- | ---: | ---: |
| Validation accuracy (1,335 images) | 94.31% | 94.91% |
| Test accuracy (1,660 images) | 96.27% | 96.02% |
| Model size | 9.17 MB | 9.17 MB |

The model was fixed and selected before exporting its test predictions; test results were not used to retune this candidate. Selection minimizes mean original/composite validation class cross-entropy (0.22702 versus 0.24951). Test accuracy decreases by four images; this tradeoff is retained rather than hidden. User selection after the demo is qualitative acceptance, not a measured live-camera accuracy estimate.

Mean single-image inference over all 2,995 validation/test images: **13.80 ms** on Mac GPU, including decoding, padding/normalization, transfer, forward pass and softmax; warmup excluded. The matched 64-validation-image baseline/current benchmark was 12.82/13.04 ms. No training or camera ran during timing. CPU/MPS probabilities differed by less than 0.00000024 in the checked example.

## Training

Existing 5,305 training images and split-local foreground/background assets only; no new camera photos were collected. Each original/composite pair has the same label. Both views receive classification supervision, plus 0.25 cosine alignment of pooled features. Training adds white-balance/gamma changes, 15% grayscale and 20% mild blur alongside small orientation-safe affine/color augmentation. No horizontal flips or rotation normalization are used.

AdamW: learning rate 0.00003, weight decay 0.0001, 16 pairs/32 views per batch, dropout 0.3, label smoothing 0.03, fixed BatchNorm statistics. Maximum 10 epochs, patience 4, learning-rate reduction on plateau; stopped at 9 and selected epoch 5. Training accuracy counts both views, not independent samples. Consistency loss is excluded from validation selection.

## Per-class recall

| Class | Validation | Test |
| --- | ---: | ---: |
| stop | 91.67% | 97.50% |
| forward | 90.13% | 95.50% |
| backward | 95.83% | 94.00% |
| left | 100.00% | 100.00% |
| right | 100.00% | 100.00% |
| speed_up | 96.45% | 96.00% |
| slow_down | 97.53% | 96.50% |
| no_or_other_gesture | 88.59% | 90.38% |

Full precision/recall/F1 and confusion matrices are in `audit/` (six files). Current representative failures and metadata groups are in `representative_errors.png`, `error_cases.csv` and `robustness_groups.csv`.

## Validation robustness and limitations

| Existing-validation condition | Previous | Current |
| --- | ---: | ---: |
| original | 94.31% | 94.91% |
| composite | 92.28% | 91.31% |
| warm | 92.73% | 93.86% |
| dim | 94.16% | 94.53% |
| blur | 92.28% | 93.33% |

These are deterministic synthetic changes to the same validation images, not independent subjects or a webcam benchmark. Changed-background accuracy regresses by 0.97 percentage points. Original validation FORWARD and BACKWARD recalls also decrease; STOP, SPEED_UP and NO/OTHER improve. LEFT/RIGHT remain 100% within this dataset, which has not guaranteed stable webcam recognition in prior experiments.

All manifest lighting/background tags are normal/plain; actual dim/cluttered subgroup estimates are unavailable. Anoshal left/right subject IDs are artificial image-index buckets, not verified person identities. Disjoint manifest IDs therefore do not establish real cross-person independence.

## Integration and demo behavior

Use `CNNPredictor.predict_bgr(frame_bgr)` on the original unmirrored OpenCV frame. The wrapper converts BGR to RGB, preserves aspect ratio while padding to 320px, applies ImageNet normalization, sets evaluation mode, and returns eight softmax probabilities in `config/labels.json` order. The current model does not use passed landmark coordinates to classify or crop.

The displayed Gesture is exactly the CNN argmax. The demo separately blocks commands when no hand is detected, confidence is below 0.37, or class 7 wins. Non-STOP commands require three consecutive matching accepted frames; STOP executes immediately after passing the gate. These rules do not rewrite probabilities or labels. Preview mirroring, score printing and the I-key input preview do not affect predictions. Start explicitly with `--model cnn`; the teammate demo otherwise defaults to MLP.

## Preservation

The complete previous handoff, including model, CSV and old reports, is retained locally at `runs/mobilenet_consistency/previous_handoff/`. Earlier experimental models, caches and logs remain local and ignored by Git. Old test-perturbation artifacts are archived rather than mixed with current-model results. Exact source hashes, settings and artifact hashes are in `training_protocol.json`; the initial checkpoint and code snapshots are retained locally in the run folder.
