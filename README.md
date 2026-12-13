# CS 441 Final Project: Hand Gesture Recognition for Robot Control

**Course:** CS 441 — Applied Machine Learning (Fall 2026, UIUC)  
**Team Members:** Boyi Zhao (`boyi2`), Nishant Menon (`nsmenon2`), Yunchen Li (`yl248`), Yu Hsien Chung (`yuhsien4`)

---

## Quick Start & Environment Setup

> **Recommended Python Version:** **Python 3.10 or 3.11** (MediaPipe wheels are most reliable on 3.9–3.12; avoid 3.13+ if installing MediaPipe).

### Option A: `venv` (Recommended)

**macOS / Linux:**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
*(If `python3.11` is not on your PATH, use `python3` if it is 3.10–3.12, or `/opt/homebrew/bin/python3.11` on Apple Silicon Macs.)*

**Windows (PowerShell):**
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Option B: Conda
```bash
conda create -n cs441-gesture python=3.11 -y
conda activate cs441-gesture
pip install -r requirements.txt
```

> **Role 3 (GPU / Colab):** If training CNNs with a CUDA GPU, install the CUDA-enabled PyTorch wheel from [pytorch.org](https://pytorch.org/get-started/locally/) before running `pip install -r requirements.txt`.

### Verify Your Setup
Run these two commands from the repository root:
```bash
python check_env.py
python -m unittest discover -s data_pipeline/tests -v
```
You can also check packages for your specific role only (e.g., `python check_env.py --role 2`).

---
## Role 4 – Model Evaluation and Robot Navigation Demo

### 1. Real-Time Robot Navigation Demo

The demo uses a trained MLP model and MediaPipe hand landmarks to
control a virtual robot in real time.

Run the following commands from the project root after installing
the project dependencies.

```bash
pip install pygame==2.6.1
python robot_nav/run_demo.py
```

Allow camera access when prompted.

### Gesture Controls

| Gesture | Robot Action |
|---|---|
| Open palm | Stop |
| Index finger pointing up | Move forward |
| Closed fist | Move backward |
| Two fingers pointing left | Turn left |
| Two fingers pointing right | Turn right |
| Thumbs up | Increase speed |
| Thumbs down | Decrease speed |
| No hand or invalid gesture | Stop / Reject command |

### Keyboard Controls

- R: Reset the navigation task
- ESC: Exit the application

### Demo Features

- Real-time visualization of 21 hand landmarks
- Gesture prediction and confidence display
- Confidence-based command rejection
- Three-frame confirmation and immediate STOP priority
- Collision detection and obstacle avoidance
- Interactive navigation with coin collection and scoring

The demo uses a confidence threshold of 0.83 to reduce unintended
robot movements. The MLP threshold selected during the original
validation analysis was 0.37.

### 2. Model Evaluation

To reproduce the validation results, run:

```bash
python eval_and_robot/evaluate_all.py
```

Validation results are saved in:

`eval_and_robot/results/`

### 3. Real-World Test Evaluation

We evaluated KNN, MLP and CNN on 228 self-collected images.

Download `images_real_test.zip` from the
[GitHub Release](https://github.com/lucasCYH/CS441-Final-Project/releases/tag/data-real-test-v1)
and place it in the project root. Extraction is not required.

Run:

```bash
python eval_and_robot/evaluate_real_test.py
```

The script generates model comparisons, classification reports,
confusion matrices, safety threshold evaluations and validation
versus real-world performance comparisons.

Results are saved in:

`eval_and_robot/real_test_results/`

All evaluations use existing trained models without retraining.
## Repository Structure

```text
.
├── config/
│   └── labels.json              # Canonical 8-class gesture & robot action mapping
├── docs/
│   ├── DATA_COLLECTION_GUIDE.md # Teammate photo collection guide for the real-world test set
│   └── examples/                # Visual reference thumbnails for all 8 gesture classes
├── data_pipeline/               # [Role 1] Dataset curation, manifest, landmark extraction
│   ├── README.md                # Detailed Role 1 pipeline & data-handoff guide
│   ├── extract_landmarks.py     # extract_landmarks(image) -> (raw_vec, norm_vec, hand_detected)
│   ├── build_manifest.py        # Subject-disjoint split, manifest.csv & dataset_stats.json
│   ├── export_landmarks.py      # Batch export to landmarks_raw.npz & landmarks_norm.npz
│   ├── build_real_test.py       # Build self-collected real-world test manifest, stats & .npz landmarks
│   ├── import_hagrid.py         # Download & curate HaGRID Sample 30k from Hugging Face
│   ├── import_anoshal_lr.py     # Import border-cropped left/right images (unmirrored view)
│   ├── generate_negatives.py    # Zero-video negative sample generator (class 7)
│   ├── manifest_real_test.csv   # 228 self-collected real-world test images (4 team members)
│   ├── real_test_stats.json     # Class, subject, tagged lighting/background & hand-detection stats
│   ├── landmarks_real_test_raw.npz  # Raw 63-D MediaPipe landmarks for real_test
│   ├── landmarks_real_test_norm.npz # Position/scale-normalized 63-D landmarks for real_test
│   └── tests/test_pipeline.py   # Unit & smoke tests
├── models_landmark/             # [Role 2] KNN, MLP, normalization ablation, preds_*.csv
├── models_image/                # [Role 3] CNN / transfer learning, Grad-CAM, preds_cnn.csv
├── eval_and_robot/              # [Role 4] Safety thresholding, unified eval, robot demo
├── check_env.py                 # Environment sanity checker for all roles
└── requirements.txt             # Shared project dependencies
```

> **Git & Dataset Distribution:** `.gitignore` excludes `.venv/`, `data_pipeline/raw/`, and `data_pipeline/images/`.
> - **Role 2 & Role 4:** `data_pipeline/manifest.csv`, `data_pipeline/landmarks_{raw,norm}.npz`, and the self-collected real-world test files (`manifest_real_test.csv`, `real_test_stats.json`, `landmarks_real_test_{raw,norm}.npz`) are tracked directly in Git — just `git clone` / `git pull` and start immediately!
> - **Role 3 (Images for CNN):** Download `images_v1.zip` from this repository's **GitHub Releases (`data-v1`)** and unzip it at the repository root (`unzip images_v1.zip`) so files live at `data_pipeline/images/{train,val,test}/img_XXXXX.jpg`. For the 228-image real-world test set, download `images_real_test.zip` from **GitHub Releases (`data-real-test-v1`)** and unzip it at the repository root so files live at `data_pipeline/images/real_test/real_XXXXX.jpg`.

---

## How Teammates Use Role 1's Outputs

### Role 2 (`models_landmark/`): Loading `.npz` Landmarks
```python
import numpy as np

data = np.load("data_pipeline/landmarks_norm.npz")  # or landmarks_raw.npz
X_train, y_train = data["X_train"], data["y_train"]  # shapes: (N, 63), (N,)
id_train, hand_train = data["id_train"], data["hand_train"]  # hand_train in {0, 1}

X_val, y_val, id_val, hand_val = data["X_val"], data["y_val"], data["id_val"], data["hand_val"]
X_test, y_test, id_test, hand_test = data["X_test"], data["y_test"], data["id_test"], data["hand_test"]

# Self-collected Real-World Test Set (228 images, 4 unseen team members)
real = np.load("data_pipeline/landmarks_real_test_norm.npz")  # or landmarks_real_test_raw.npz
X_real, y_real = real["X_real_test"], real["y_real_test"]
id_real, hand_real = real["id_real_test"], real["hand_real_test"]
```
- `X_*` is `float32` of shape `(N, 63)` (21 landmarks × `(x, y, z)`).
- When `hand_* == 0` (MediaPipe detected no hand), `X_*[i]` is an all-zero vector.

### Role 3 (`models_image/`): Loading `manifest.csv` & Images
```python
import pandas as pd
from PIL import Image

df = pd.read_csv("data_pipeline/manifest.csv")
train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "val"]
test_df = df[df["split"] == "test"]

sample = train_df.iloc[0]
img = Image.open(sample["filepath"]).convert("RGB")  # relative to repo root
label = int(sample["label_id"])  # 0..7 matching config/labels.json

# Self-collected Real-World Test Set (unzip images_real_test.zip at repo root)
real_df = pd.read_csv("data_pipeline/manifest_real_test.csv")  # split == "real_test"; metadata_tagged indicates explicit lighting/bg tags
```

### Role 4 (`eval_and_robot/`): Live Landmark Extraction
```python
from data_pipeline.extract_landmarks import extract_landmarks

# Accepts OpenCV BGR np.ndarray (default), RGB np.ndarray (color_format="rgb"),
# PIL.Image, or image file path.
raw_vec, norm_vec, hand_detected = extract_landmarks(frame_bgr)
```

---

## Finalized Project Specifications

### 1. Gesture Classes (`config/labels.json`)

| `label_id` | `name` | Example | Hand Pose Definition | Robot Action |
| :---: | :--- | :---: | :--- | :--- |
| `0` | `stop` | <img src="docs/examples/0_stop.jpg" width="96" alt="stop" /> | Open palm facing camera (all 5 fingers extended) | Halt immediately (`v = 0, w = 0`) |
| `1` | `forward` | <img src="docs/examples/1_forward.jpg" width="96" alt="forward" /> | Index finger pointing up (other fingers curled) | Move forward (`v = +v_curr, w = 0`) |
| `2` | `backward` | <img src="docs/examples/2_backward.jpg" width="96" alt="backward" /> | Closed fist (all fingers curled) | Move backward (`v = -v_curr, w = 0`) |
| `3` | `left` | <img src="docs/examples/3_left.jpg" width="96" alt="left" /> | Two-finger gun pointing to user's left *(points right in unmirrored camera view; index & middle extended, thumb up)* | Turn left (`v = 0, w = +w_turn`) |
| `4` | `right` | <img src="docs/examples/4_right.jpg" width="96" alt="right" /> | Two-finger gun pointing to user's right *(points left in unmirrored camera view; index & middle extended, thumb up)* | Turn right (`v = 0, w = -w_turn`) |
| `5` | `speed_up` | <img src="docs/examples/5_speed_up.jpg" width="96" alt="speed_up" /> | Thumbs up (other fingers curled) | Increase speed (`v_curr += step`) |
| `6` | `slow_down` | <img src="docs/examples/6_slow_down.jpg" width="96" alt="slow_down" /> | Thumbs down (other fingers curled) | Decrease speed (`v_curr -= step`) |
| `7` | `no_or_other_gesture` | <img src="docs/examples/7_no_or_other_gesture.jpg" width="96" alt="no_or_other_gesture" /> | No hand in frame, relaxed/occluded hand, or any non-command gesture (e.g., peace sign, OK, rock) | `NO_COMMAND` (do nothing) |

> **Important Orientation Note:** Because `forward`, `left`, `right`, `speed_up`, and `slow_down` depend on hand direction, **do not normalize rotation** in landmarks (position & scale normalization only) and **do not use horizontal flip or large rotations** (> ±15°) in CNN image augmentation.

### 2. Standardized CSV Formats

#### A. Dataset Manifest — `data_pipeline/manifest.csv` *(Role 1 → Roles 2, 3, 4)*
```csv
image_id,filepath,label_id,split,subject_id,lighting,background
img_00001,data_pipeline/images/train/img_00001.jpg,0,train,member_01,normal,plain
```
- `label_id`: integer `0`–`7` matching `config/labels.json`
- `split`: `train` | `val` | `test` (strictly subject-disjoint: no `subject_id` in `test` may appear in `train` or `val`)
- `subject_id`: person identifier (e.g., `kaggle_001`, `member_01`, `friend_03`, or `none` for empty background)
- `lighting`: `bright` | `normal` | `dim`
- `background`: `plain` | `cluttered`

#### B. Model Predictions — `preds_<model>.csv` *(Roles 2 & 3 → Role 4)*
- Expected filenames:
  - Role 2: `models_landmark/preds_knn.csv`, `models_landmark/preds_mlp.csv`, `models_landmark/preds_knn_raw.csv`, `models_landmark/preds_mlp_raw.csv`
  - Role 3: `models_image/preds_cnn.csv`
```csv
image_id,split,true_label,hand_detected,prob_0,prob_1,prob_2,prob_3,prob_4,prob_5,prob_6,prob_7,inference_ms
img_01024,test,0,1,0.972,0.004,0.005,0.003,0.002,0.006,0.003,0.005,1.84
```
- `split`: `val` or `test`
- `hand_detected`: `1` if a hand was detected, `0` if MediaPipe detected no hand (for CNN in Role 3, always set `1`)
- `prob_0`–`prob_7`: predicted class probabilities summing to `1.0`
- `inference_ms`: per-image inference time in milliseconds

---

## Independent 4-Person Division of Labor

Each member owns an exclusive folder (`data_pipeline/`, `models_landmark/`, `models_image/`, `eval_and_robot/`). Tasks that require another teammate's output are explicitly tagged with **`[Waits for Role X]`**.

---

### Role 1: Data Engineering & Landmark Feature Pipeline (`data_pipeline/`)
- **Dependencies:** None.
- **Guide:** See [data_pipeline/README.md](data_pipeline/README.md) for commands and folder conventions.

#### Tasks
1. **Dataset Acquisition & Curation**
   - Collect and clean public hand gesture datasets (e.g., Kaggle / HaGRID / LeapGestRecog) matching `config/labels.json`.
   - Curate self-collected photos across varying angles, lighting, and backgrounds.
   - Enforce a **strict subject-disjoint split**: make sure people (`subject_id`) in `test` never appear in `train` or `val`.
2. **Negative Sample Expansion (`7: no_or_other_gesture`)**
   - **Recommended composition** (target size: ~1.2×–1.5× a single command class, capped at ≤ 25–30% of total data; include all subtypes in both `train/val` and `test`):
     - *Other non-command gestures (~40%, hard negatives):* peace/V-sign, OK, rock, 3/4 fingers, call sign (repurpose unused classes from public datasets like HaGRID).
     - *Relaxed / transitional hands & holding objects (~25%):* resting hands, mid-motion transitions, holding a phone/pen/bottle (or HaGRID's `no_gesture` class).
     - *Empty backgrounds / no hand (~20%):* room, desk, wall, or non-hand background crops (`generate_negatives.py crop-bg`).
     - *Partial / occluded hands (~15%):* cropped fingers, half-visible hands, motion blur (`generate_negatives.py corrupt-hands`).
3. **Manifest & Dataset Statistics**
   - Generate `data_pipeline/manifest.csv` following the finalized schema above.
   - Output dataset summary statistics (`data_pipeline/dataset_stats.json`).
4. **Hand Landmark Extraction & Normalization**
   - Build `data_pipeline/extract_landmarks.py` exposing `extract_landmarks(image) -> (raw_vec, norm_vec, hand_detected)`.
   - Implement **position and scale normalization** (wrist-centered translation + hand-span scaling, preserving orientation) and fallback output when no hand is detected (zero vector + `hand_detected=False`).
5. **Feature Export**
   - Batch-extract landmarks for the full dataset and export `data_pipeline/landmarks_raw.npz` and `data_pipeline/landmarks_norm.npz`.

- **Deliverables:** `manifest.csv`, raw image folder, `landmarks_raw.npz`, `landmarks_norm.npz`, `extract_landmarks.py`, dataset statistics.
- **Out of Scope:** Training ML models, CNN augmentation, final evaluation metrics/charts, confidence thresholding, robot demo.
- **Report Sections Owned:** Dataset Design, Data Collection & Subject-Split Protocol, Landmark Extraction & Normalization.

---

### Role 2: Landmark-Based Models & Normalization Ablation (`models_landmark/`)
- **Dependencies:** **`[Waits for Role 1]`** for final `landmarks_raw.npz` and `landmarks_norm.npz` (scripts and model code can be written beforehand with dummy arrays).

#### Tasks
1. **KNN Baseline Training & Tuning** — **`[Waits for Role 1: landmarks_norm.npz]`**
   - Train KNN and tune hyperparameters on `val` (`k`, distance metric: Euclidean / Manhattan / Cosine, uniform vs. distance weighting).
2. **MLP Model Design & Training** — **`[Waits for Role 1: landmarks_norm.npz]`**
   - Design, train, and tune an MLP classifier (architecture, Dropout, BatchNorm, learning rate, early stopping, class weights if imbalanced).
   - Log training and validation loss/accuracy curves.
3. **Normalization Ablation Study** — **`[Waits for Role 1: landmarks_raw.npz & landmarks_norm.npz]`**
   - Compare KNN and MLP trained on raw vs. normalized landmarks to verify the effect of position/scale normalization.
4. **Model Export & Prediction CSVs** — **`[Waits for Role 1: landmarks_norm.npz]`**
   - Save trained weights (`knn_model.joblib`, `mlp_model.pt`) and a `predict_proba(norm_vec)` inference wrapper, measuring average latency (`inference_ms`).
   - Export `preds_knn.csv`, `preds_mlp.csv`, `preds_knn_raw.csv`, and `preds_mlp_raw.csv` in the finalized CSV format.

- **Deliverables:** Saved KNN & MLP models, inference wrapper, prediction CSVs, training curves, normalization ablation results.
- **Out of Scope:** Data collection/splitting, landmark extraction/normalization math, CNN/image models, confidence thresholding, cross-model evaluation charts, robot demo.
- **Report Sections Owned:** Landmark-Based Models (KNN Baseline, MLP Architecture & Tuning, Normalization Ablation Study).

---

### Role 3: End-to-End Image-Based Model (`models_image/`)
- **Dependencies:** **`[Waits for Role 1]`** for final `manifest.csv` and raw image dataset (DataLoader, augmentations, and model code can be written beforehand with dummy images).

#### Tasks
1. **Image Preprocessing & Data Augmentation** — **`[Waits for Role 1: manifest.csv & images]`**
   - Build an image DataLoader with orientation-safe augmentations (small rotation ≤ ±15°, brightness/contrast jitter, mild scale/crop, random erasing; **no horizontal flip**).
2. **CNN / Transfer Learning Training & Tuning** — **`[Waits for Role 1: manifest.csv & images]`**
   - Train and tune a direct image classifier (e.g., **MobileNetV2** or **ResNet18** transfer learning; optionally compare frozen backbone vs. fine-tuning) across all 8 classes.
   - Log training and validation learning curves.
3. **Image-Domain Error & Robustness Analysis** — **`[Waits for Role 1: manifest.csv & images]`**
   - Analyze failure modes specific to direct image input (cluttered backgrounds, dim lighting, hand distance/scale) with representative error cases or Grad-CAM visualizations.
4. **Model Export & Prediction CSVs** — **`[Waits for Role 1: manifest.csv & images]`**
   - Save trained weights (`cnn_model.pt`) and a `predict_proba(image)` inference wrapper, measuring single-image latency (`inference_ms`) and model size (MB).
   - Export `preds_cnn.csv` in the finalized CSV format.

- **Deliverables:** Saved CNN model, inference wrapper, `preds_cnn.csv`, training curves, image-domain error / Grad-CAM analysis.
- **Out of Scope:** Data collection/splitting, MediaPipe/landmark extraction, KNN/MLP models, confidence thresholding, cross-model evaluation suite, robot demo.
- **Report Sections Owned:** Image-Based End-to-End Model (CNN/Transfer Learning Architecture, Data Augmentation, Image-Domain Error Analysis).

---

### Role 4: Safety Thresholding, Unified Evaluation & Robot Control Prototype (`eval_and_robot/`)
- **Dependencies:**
  - **`[Waits for Roles 2 & 3]`** for final `preds_knn.csv`, `preds_mlp.csv`, and `preds_cnn.csv` to run threshold tuning and final evaluation.
  - **`[Waits for Role 1 + Best Model from Role 2/3]`** to connect the live end-to-end demo (evaluation script, safety controller, and robot simulator UI can be built beforehand using dummy inputs).

#### Tasks
1. **Gesture-to-Robot Action Space Implementation** *(No dependency)*
   - Implement the formal command controller mapping `config/labels.json` classes to robot control commands (velocity `v`, turn rate `w`, emergency `stop` priority, multi-frame debouncing).
2. **Safety Confidence Thresholding (`safety_controller.py`)** — **`[Waits for Roles 2 & 3: val preds_*.csv]`**
   - Implement the abstention rule (`max(probs) < tau` or `hand_detected == 0` or predicted class `== 7` → `NO_COMMAND`).
   - Sweep threshold `tau` on `val` to achieve **≥ 98% accuracy on accepted commands** while minimizing **False Command Rate** on `no_or_other_gesture`; plot Accuracy vs. Coverage / Rejection Rate curves.
3. **Unified Cross-Model Evaluation (`evaluate_all.py`)** — **`[Waits for Roles 2 & 3: test preds_*.csv]`**
   - Compute and generate all final Test Set comparison metrics and figures across KNN, MLP, and CNN:
     - Overall Accuracy (vs. 98% target)
     - Per-class **Precision, Recall, and F1-score**
     - **Confusion Matrices**
     - Summary comparison table (Accuracy, Macro-F1, False Command Rate, `inference_ms`)
4. **End-to-End Robot Control Demo / Simulator** — **`[Waits for Role 1: extract_landmarks.py & Role 2/3: best saved model]`**
   - Build a lightweight 2D robot simulator (e.g., Pygame/Matplotlib) or live webcam visualizer showing input image, predicted gesture, confidence score, safety gate status (`EXECUTED` vs. `BLOCKED / NO_COMMAND`), and robot movement response.

- **Deliverables:** `evaluate_all.py`, final comparison tables & figures, `safety_controller.py`, robot simulator/demo script, demo video/screenshots.
- **Out of Scope:** Data collection/cleaning, landmark extraction/normalization, training any ML models.
- **Report Sections Owned:** Unified Evaluation & Model Comparison, Safety Confidence Thresholding, Robot Action Space & Prototype Demo, Conclusion & Future Work.

---

## Responsibility & Dependency Summary

| Role | Exclusive Folder | Core Ownership | Waits For |
| :--- | :--- | :--- | :--- |
| **Role 1** | `data_pipeline/` | Dataset curation, subject-disjoint split, negative samples, landmark extraction & normalization | None |
| **Role 2** | `models_landmark/` | KNN baseline, MLP model, landmark normalization ablation, `preds_knn.csv` & `preds_mlp.csv` | **Role 1** (`landmarks_*.npz`) |
| **Role 3** | `models_image/` | Image augmentation, CNN / Transfer Learning model, image error analysis, `preds_cnn.csv` | **Role 1** (`manifest.csv` & images) |
| **Role 4** | `eval_and_robot/` | Confidence thresholding, unified metrics/charts (Acc/Prec/Rec/F1/CM), robot action space & demo | **Roles 2 & 3** (`preds_*.csv` & best model) + **Role 1** (`extract_landmarks.py`) |
