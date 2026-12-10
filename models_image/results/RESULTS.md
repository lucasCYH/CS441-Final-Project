# Role 3: Image-Based End-to-End Model

## Architecture and training

We fine-tuned an ImageNet-pretrained MobileNetV2 with an eight-class linear output layer. Images were EXIF-corrected, converted to RGB, padded to a square, resized to 224×224 and normalized with ImageNet channel statistics. Training augmentation used rotation within ±10°, translation within 4%, scaling from 0.9 to 1.05, brightness/contrast jitter, and mild random erasing. Horizontal flipping was excluded to preserve directional gesture labels.

The selected experiment was `finetuned`; its original history is preserved in `experiment_histories/finetuned.csv`. The selected checkpoint and final predictions are the original artifacts. Selected the lowest validation cross-entropy across the completed experiments; each run also selected its epoch by validation loss. No test predictions were used.

Training used AdamW with learning rate 0.0003, weight decay 0.0001, batch size 32, seed 42, and patience 5. All 5,305 training images were used; validation contained 1,335 images and test contained 1,660 images. Subjects were pairwise disjoint across these splits.

The saved checkpoint is from epoch 5, with validation loss 0.2602 and validation accuracy 90.56%. Model selection used validation results only; test results were generated after selection.

## Prediction handoff and measured performance

| Split | Images | Accuracy |
| --- | ---: | ---: |
| test | 1660 | 92.35% |
| val | 1335 | 90.56% |

Checkpoint size is 9.17 MB (decimal). On `mps`, mean single-image latency was 9.53 ms and median latency was 9.40 ms. Timing includes image decoding, preprocessing, transfer, model execution and softmax, with one warmup excluded. This is not a pure network-forward benchmark.

`preds_cnn.csv` includes every validation and test image, class probabilities in label order 0–7, and `hand_detected=1` as required by the CNN contract.

## Image-domain error and robustness analysis

All manifest rows are tagged `normal/plain`; therefore real dim-light and cluttered-background subgroup performance cannot be estimated from these tags. Representative mistakes are shown in `representative_errors.png`, with full metadata in `error_cases.csv`.

Visual inspection of the high-confidence error gallery shows small hands in full-body images (for example `img_06955` and `img_05619`) and non-command two-finger poses misclassified as commands (for example `img_08121`, `img_08140` and `img_08160`). Room furnishings, patterned clothing and backlighting are visible in some examples despite the uniform metadata. These are qualitative observations, not proof that backgrounds caused the mistakes. The negative gesture errors also show that a high softmax probability alone does not guarantee a valid command.

Fixed artificial test perturbations were evaluated after selecting the model:

| Test condition | Images | Accuracy |
| --- | ---: | ---: |
| dim_0.5 | 1660 | 91.87% |
| original | 1660 | 92.35% |
| scale_0.65 | 1660 | 85.66% |

`dim_0.5` changed accuracy by -0.48 percentage points relative to original inputs.
`scale_0.65` changed accuracy by -6.69 percentage points relative to original inputs.

The scale condition shrinks the entire image onto neutral padding, rather than measuring actual hand-to-camera distance. Artificial brightness and scale tests do not establish robustness to real clutter, occlusion, or deployment cameras.

Most frequent test-set confusions:

- no_or_other_gesture → forward: 24 images.
- forward → backward: 14 images.
- no_or_other_gesture → stop: 12 images.
- backward → forward: 12 images.
- stop → forward: 7 images.

Confidence thresholding, command safety, and unified cross-model evaluation are owned by Role 4. The accuracy above describes unthresholded eight-class classification and does not reach the project’s 98% target. Accepted-command accuracy after safety gating must be evaluated separately by Role 4.

## Reproducibility

Manifest SHA-256: `207cbcb7cefa70b418e32cb35d9589fa39d66f733de4aa7fe300da0cec373170`.

The checkpoint stores the training configuration, seed, labels, input size and selected epoch. See `selection.json`, `tuning_summary.csv`, `history.csv`, `learning_curves.png` and `experiment_histories/` for experiment evidence. Seeds do not ensure identical results across different accelerators.
