# Role 1: `data_pipeline/` — Data Engineering & Landmark Feature Pipeline

This folder contains the data curation, manifest generation, subject-disjoint splitting, negative sample generation, and MediaPipe hand-landmark extraction pipeline.

---

## 1. Environment Setup

> **Recommended Python Version:** **Python 3.10 or 3.11** (avoid 3.13+ for MediaPipe compatibility).

### macOS / Linux (`venv`)
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Windows PowerShell (`venv`)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Conda (Any OS)
```bash
conda create -n cs441-gesture python=3.11 -y
conda activate cs441-gesture
pip install -r requirements.txt
```

Verify installation from the **repository root**:
```bash
python check_env.py --role 1
python -m unittest discover -s data_pipeline/tests -v
```

> **Note on MediaPipe versions:** `extract_landmarks.py` supports both legacy `mp.solutions.hands` and newer `mp.tasks.vision.HandLandmarker`. If your installed MediaPipe uses the Tasks API, `hand_landmarker.task` (~7.5 MB) is downloaded automatically on first run into `data_pipeline/assets/hand_landmarker.task`.

---

## 2. Raw Data Folder Convention

Place raw images under `data_pipeline/raw/` (ignored by git):

```text
data_pipeline/raw/
├── train_val/
│   ├── kaggle_001/
│   │   ├── stop/                # or folder named "0"
│   │   ├── forward/             # or "1"
│   │   ├── backward/            # or "2"
│   │   ├── left/                # or "3"
│   │   ├── right/               # or "4"
│   │   ├── speed_up/            # or "5"
│   │   ├── slow_down/           # or "6"
│   │   └── no_or_other_gesture/ # or "7"
│   └── none/                    # empty background images (no person / no hand)
│       └── no_or_other_gesture/
└── test/                        # STRICTLY different people from train_val!
    ├── member_01/
    │   ├── stop/
    │   └── ...
    └── friend_01/
        └── ...
```

- **Strict Subject-Disjoint Rule:** Any `subject_id` (other than `none`) appearing in both `train_val/` and `test/` will cause `build_manifest.py` to raise an error.
- **Optional Lighting & Background Tags:** Prefix filenames with `{bright|normal|dim}_{plain|cluttered}__<name>.jpg` (e.g., `dim_cluttered__001.jpg`), or put them inside subfolders named `bright`/`normal`/`dim` and `plain`/`cluttered`. Defaults to `normal` and `plain`.

---

## 3. Running the Full Role 1 Pipeline

Run all commands from the **repository root**.

### Step A: Import HaGRID Sample 30k + Anoshal Left/Right
```bash
python -m data_pipeline.import_hagrid --per-class 800 --test-per-class 200 --neg-ratio 1.3
python -m data_pipeline.import_anoshal_lr --per-class 800 --test-per-class 200 --border-px 8
```
- `import_hagrid.py` downloads `cj-mills/hagrid-sample-30k-384p` via Hugging Face, preserves `user_id` for subject-disjoint splits, skips ambiguous classes (`mute`, `stop_inverted`), and generates all 4 subtypes of class `7` (`no_or_other_gesture`): hard negatives, `no_gesture` relaxed-hand crops (≥ 80 px), empty background crops (≥ 80 px), and partial/blurred/occluded variants.
- `import_anoshal_lr.py` strips the 8 px OpenCV border and maps folders to the unmirrored robot-camera perspective (user's left → image right; user's right → image left).

### Step A2: (Optional) Standalone Zero-Video Negative Generators
```bash
# 1. Crop empty background patches avoiding hand bounding boxes (HaGRID JSON format)
python -m data_pipeline.generate_negatives crop-bg \
  --annotations path/to/hagrid_ann.json \
  --images-dir path/to/hagrid_images \
  --output-dir data_pipeline/raw/train_val/none/no_or_other_gesture \
  --max-crops 300

# 2. Generate partial / motion-blurred / occluded hands from non-command gesture images
python -m data_pipeline.generate_negatives corrupt-hands \
  --input-dir path/to/non_command_gestures \
  --output-dir data_pipeline/raw/train_val \
  --max-images 300
```

### Step B: Build & Validate `manifest.csv` + Dataset Stats
```bash
python -m data_pipeline.build_manifest --val-ratio 0.2 --seed 42
```
Outputs:
- `data_pipeline/images/{train,val,test}/img_XXXXX.jpg` (EXIF-corrected, RGB JPEG, resized ≤ 640px)
- `data_pipeline/manifest.csv`
- `data_pipeline/dataset_stats.json`

To re-validate an existing manifest without rebuilding:
```bash
python -m data_pipeline.build_manifest --validate-only
```

### Step C: Batch-Extract Landmarks (`.npz` for Role 2)
```bash
python -m data_pipeline.export_landmarks
```
Outputs:
- `data_pipeline/landmarks_raw.npz`
- `data_pipeline/landmarks_norm.npz`

### Step D: Build Self-Collected Real-World Test Set (`real_test`)
Place self-collected team/friend photos under `data_pipeline/raw/real_test/<subject_id>/<label_name>/` (following `docs/DATA_COLLECTION_GUIDE.md`), then run:
```bash
python -m data_pipeline.build_real_test
```
Outputs (kept separate from the public `manifest.csv` so trained models can be evaluated without retraining):
- `data_pipeline/images/real_test/real_XXXXX.jpg` (EXIF-transposed RGB JPEG, ≤ 640 px; gitignored, distributed via GitHub Releases `data-real-test-v1` as `images_real_test.zip`)
- `data_pipeline/manifest_real_test.csv` — 228 real-world test rows (`split="real_test"`, plus `metadata_tagged` boolean marking the 115 explicitly tagged `bright`/`normal`/`dim` and `plain`/`cluttered` images)
- `data_pipeline/real_test_stats.json` — per-subject, per-class, tagged lighting/background, and MediaPipe hand-detection statistics
- `data_pipeline/landmarks_real_test_raw.npz` — raw 63-D MediaPipe landmarks (`X_real_test`, `y_real_test`, `id_real_test`, `hand_real_test`)
- `data_pipeline/landmarks_real_test_norm.npz` — wrist-centered, max-span-scaled 63-D landmarks (`X_real_test`, `y_real_test`, `id_real_test`, `hand_real_test`)

---

## 4. Output Contracts for Teammates

### Role 2 (`models_landmark/`): `.npz` Feature Files
Both `landmarks_raw.npz` and `landmarks_norm.npz` contain identical keys and ordering:
- `X_train`, `X_val`, `X_test`: `np.float32`, shape `(N, 63)` (21 landmarks × `(x, y, z)`)
- `y_train`, `y_val`, `y_test`: `np.int64`, shape `(N,)`, integer labels `0`–`7`
- `id_train`, `id_val`, `id_test`: string array of `image_id` matching `manifest.csv`
- `hand_train`, `hand_val`, `hand_test`: `np.int8`, `1` if MediaPipe detected a hand else `0`

For the self-collected real-world test set, `landmarks_real_test_raw.npz` and `landmarks_real_test_norm.npz` follow the same schema with keys `X_real_test`, `y_real_test`, `id_real_test`, `hand_real_test` (matching `manifest_real_test.csv`).

Normalization applied in `landmarks_norm.npz`:
1. Translate wrist (landmark `0`) to `(0, 0, 0)`.
2. Divide all 21 landmarks by the max 3D Euclidean distance from the wrist.
3. **No rotation normalization** (preserves direction for `forward`, `left`, `right`, `speed_up`, `slow_down`).

### Role 3 (`models_image/`): `manifest.csv` + Standardized Images
Columns: `image_id,filepath,label_id,split,subject_id,lighting,background`  
All `filepath` entries are POSIX relative paths from the repo root (e.g., `data_pipeline/images/train/img_00001.jpg`).  
For real-world testing, `manifest_real_test.csv` uses the same columns with `split="real_test"` plus `metadata_tagged` (`True`/`False`) indicating whether `lighting`/`background` were explicitly annotated in the source filename/folder (unzip `images_real_test.zip` at the repo root so images sit at `data_pipeline/images/real_test/real_XXXXX.jpg`).

### Role 4 (`eval_and_robot/`): Live Extraction API
```python
from data_pipeline.extract_landmarks import extract_landmarks

# image: OpenCV BGR np.ndarray (default), RGB np.ndarray (color_format="rgb"),
#        PIL.Image, or path string / Path
raw_vec, norm_vec, hand_detected = extract_landmarks(image)
# raw_vec:  np.ndarray (63,), float32
# norm_vec: np.ndarray (63,), float32
# hand_detected: bool (False -> both vectors are all zeros)
```
