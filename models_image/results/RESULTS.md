# Dual-view MobileNetV2 results

The user selected this model after qualitatively observing improvement in the demo. No measured webcam accuracy is claimed. Formal checkpoint SHA-256: `c519495dce09315b1fbfdc356e4cb81d1bb27f0bcfcf5b42ad83cf93fb253f89`. The model, prediction CSV, learning curves, error cases and audit matrices match this checkpoint.

## Architecture and preprocessing

A single shared MobileNetV2 backbone encodes two RGB views: the unmirrored full image and a padded, unrotated hand crop. Pooled 1280-dimensional features from each view are concatenated and classified by a learned eight-way linear head. The classifier consumes RGB features, not landmark coordinates. There is no MLP classifier, directional rule, or class-dependent routing.

Role 1 MediaPipe landmarks locate the crop only. This is an additional inference dependency compared with the previous full-frame model. The wrapper uses the existing extractor automatically, or reuses caller-provided raw landmarks and detection flag. When localization fails, the full image is used in both views, as in training. Both views preserve aspect ratio, pad to 320px and use ImageNet normalization. Camera input must remain unmirrored; preview mirroring is display-only.

Initialization copied the baseline feature weights and classifier into the global half, with zero local-head weights. Baseline-equivalent outputs before optimization and nonzero local-head training gradients were verified. Model size is **9.21 MB**; the backbone is shared, not duplicated.

## Training and selection

Only existing manifest train/val images and raw landmark annotations were used. Neither newly collected real-world test photos nor original test images were used for training or selection. Six epochs used AdamW, backbone/head learning rates 0.00001/0.0001, batch 16 images (32 views), dropout 0.3, label smoothing 0.03, frozen BatchNorm and orientation-safe appearance augmentation. No horizontal flips or rotation normalization. Lowest original-validation class cross-entropy selected epoch 4, not the final epoch. This is a combined architecture/preprocessing experiment, not an isolated retraining ablation.

## Selected-model results

| Metric | Previous single-view | Current dual-view |
| --- | ---: | ---: |
| Validation, 1,335 images | 94.91% | 95.51% |
| Test, 1,660 images | 96.02% | 96.87% |

Fresh localization on all validation images agrees with cached-landmark accuracy (95.51%). Training validation tensors and inference with the same landmarks produce matching probabilities. Mean full-pipeline inference over all 2,995 validation/test images is **34.07 ms/image**, including fresh localization, decoding, both views, CNN and softmax; warmup excluded, with no concurrent training or camera. The previous 13.80 ms excluded localization and is not an equivalent end-to-end comparison. The demo reuses its existing localization, avoiding a second detection call.

| Class | Validation recall | Test recall |
| --- | ---: | ---: |
| stop | 96.11% | 99.00% |
| forward | 90.13% | 96.00% |
| backward | 96.43% | 96.00% |
| left | 100.00% | 100.00% |
| right | 100.00% | 100.00% |
| speed_up | 95.86% | 96.50% |
| slow_down | 99.38% | 97.00% |
| no_or_other_gesture | 86.96% | 91.92% |

Full precision/recall/F1 and confusion matrices remain in `audit/` (six files). Original-validation NO/OTHER recall decreases from 88.59% to 86.96%, and SPEED_UP from 96.45% to 95.86%. STOP improves from 91.67% to 96.11%. These tradeoffs are retained explicitly.

Within the same trained model, zeroing local features reduces validation accuracy to 94.76%; replacing the localized view with another full image gives 95.21%. These are branch-occlusion checks, not independently retrained controls or proof of webcam improvement.

## Limitations and integration

Anoshal left/right subject IDs are artificial index buckets, so split IDs do not prove actual cross-person independence. LEFT/RIGHT remain 100% on the existing validation/test distribution, which has not guaranteed live success in previous trials. No quantified real-camera claim is made. All manifest lighting/background tags are normal/plain; actual dim/cluttered subgroup estimates are unavailable.

Sync `model.py`, `data.py`, `inference.py`, Role 1 extractor/assets and the weights. An old single-view model definition cannot load this head correctly. Use `CNNPredictor.predict_bgr(frame)`; callers may provide raw landmarks and detection flag to reuse localization. The GUI Gesture is the unmodified CNN argmax. Hand presence, confidence 0.37, class-7 rejection, three-frame confirmation and immediate accepted STOP affect command execution only. The default demo remains MLP; use `--model cnn` for this formal CNN.

The complete previous handoff is retained locally at `runs/mobilenet_dual_view/previous_handoff/`. Earlier experiments, caches and logs remain retained and ignored by Git. Old single-view perturbation results are archived instead of being labeled as current-model results. Exact settings/source/artifact hashes are in `training_protocol.json`.
