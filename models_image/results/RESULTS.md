# Spatial-hand MobileNetV2 results

The formal checkpoint is the spatial model the user reported as substantially better in the webcam demo. SHA-256: `ce3dac9176d07bf9c40715c7f57b08863e7aefdacb4cb67a3f32197074e7fba0`. This is a qualitative live observation, not a measured webcam accuracy.

## Architecture and training

A shared pretrained MobileNetV2 encodes a masked full-frame image and a hand crop. A global average descriptor (1280 features) and a 2×2 hand descriptor (5120 features) feed an eight-class linear head. MediaPipe coordinates create an approximate palm/finger mask and locate the crop; classification uses RGB CNN features. No MLP output or directional override changes the CNN probabilities. Missing localization uses the full frame for both views. Inputs remain unmirrored, preserve aspect ratio, pad to 320px and use ImageNet normalization.

Two epochs used AdamW, backbone/head learning rates 0.00001/0.0001, batch size 16, dropout 0.3, label smoothing 0.03 and frozen BatchNorm. Training-only augmentation includes appearance changes, existing-training-photo face composites, LEFT/RIGHT mirrors with swapped labels, ±30° image/landmark rotation and aspect ratios about 0.70–1.42. These are custom training extensions to the original conservative augmentation recommendation. Epoch 1 was selected by original-validation cross-entropy. Original test images and newly collected real-world test photos were excluded from training and checkpoint selection; user screenshots were diagnosis only.

The spatial head was initialized from the previous dual-view weights with baseline-equivalent 320px outputs (checked maximum logit error about 0.0000012); distinct quadrant gradients and training/inference preprocessing parity passed.

## Exported evaluation

| Split | Images | Accuracy | Macro F1 | FCR before safety gating | Mean complete latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| val | 1335 | 93.33% | 93.44% | 6.52% | 36.576 ms |
| test | 1660 | 94.58% | 94.74% | 3.08% | 36.122 ms |

Mean complete inference across all 2,995 images is 36.325 ms; model size is 9.34 MB. Timing includes fresh localization, decoding/preprocessing, both RGB views, CNN and softmax, with warmup excluded. Landmark-model classifier-only timings are not equivalent end-to-end measurements.

FCR here is the fraction of true NO/OTHER images whose argmax is a command class, before confidence or temporal gating. All validation/test images are included, including localization failures. The required CNN prediction CSV hand_detected field remains 1 under the repository handoff convention.

| Class | Validation recall | Test recall |
| --- | ---: | ---: |
| stop | 93.33% | 96.50% |
| forward | 86.84% | 91.00% |
| backward | 90.48% | 88.00% |
| left | 100.00% | 100.00% |
| right | 100.00% | 100.00% |
| speed_up | 91.72% | 91.00% |
| slow_down | 90.74% | 92.50% |
| no_or_other_gesture | 93.48% | 96.92% |

## Comparisons and limitations

Previous formal dual-view checkpoint validation/test accuracy was 95.51%/96.87%. The spatial model trades some original-dataset accuracy for the user-observed live improvement; see comparison.csv. Relative to its immediate rotation-candidate initialization, fresh validation improved 92.43%→93.33%, while BACKWARD recall decreased 91.07%→90.48%.

A fixed validation stress check uses 40 source images each for LEFT, RIGHT and SPEED_UP, with nine aspect/tilt combinations per image. Correct cases improved 352→359, 356→360 and 327→340 out of 360 per class. These are repeated synthetic transformations, not independent camera samples or genuine 3D viewpoints.

Anoshal LEFT/RIGHT subject IDs are artificial index buckets, so disjoint manifest IDs do not establish actual cross-person independence. All original manifest conditions are tagged normal/plain; measured dim/cluttered subgroup performance is unavailable. Palm/finger masks are approximate and may retain background or remove hand edges. The self-collected real-world test set was not evaluated by this handoff export.

Sync cnn_model.pt with model.py, inference.py and data.py plus the Role 1 extractor/asset. Training-only face assets are not needed at inference. Use CNNPredictor.predict_bgr on the original unmirrored OpenCV frame; caller landmarks can be reused. The old complete handoff is retained in runs/mobilenet_spatial_hand/previous_handoff/.
