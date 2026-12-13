"""Build the self-collected Real-World Test Set manifest, images, and landmarks.

Scans `data_pipeline/raw/real_test/<subject_id>/<label_name>/`, standardizes all
images (EXIF-transposed RGB JPEG, longest side <= 640 px) into
`data_pipeline/images/real_test/real_XXXXX.jpg`, writes:
- `data_pipeline/manifest_real_test.csv`
- `data_pipeline/real_test_stats.json`
- `data_pipeline/landmarks_real_test_raw.npz`
- `data_pipeline/landmarks_real_test_norm.npz`

This keeps the self-collected real-world test set cleanly separated from the
public train/val/test split (`data_pipeline/manifest.csv`) so trained models can
be evaluated directly without retraining or altering public split hashes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from data_pipeline.build_manifest import (
    DEFAULT_LABELS_PATH,
    IMAGE_EXTENSIONS,
    MANIFEST_COLUMNS,
    REPO_ROOT,
    VALID_BACKGROUND,
    VALID_LIGHTING,
    _save_standardized_jpeg,
    load_label_map,
    parse_lighting_background,
    resolve_label_id,
)
from data_pipeline.extract_landmarks import LANDMARK_DIM, HandLandmarkExtractor

DEFAULT_REAL_RAW_DIR = REPO_ROOT / "data_pipeline" / "raw" / "real_test"
DEFAULT_REAL_IMAGES_DIR = REPO_ROOT / "data_pipeline" / "images" / "real_test"
DEFAULT_REAL_MANIFEST = REPO_ROOT / "data_pipeline" / "manifest_real_test.csv"
DEFAULT_REAL_STATS = REPO_ROOT / "data_pipeline" / "real_test_stats.json"
DEFAULT_REAL_RAW_NPZ = REPO_ROOT / "data_pipeline" / "landmarks_real_test_raw.npz"
DEFAULT_REAL_NORM_NPZ = REPO_ROOT / "data_pipeline" / "landmarks_real_test_norm.npz"

_META_PREFIX_RE = re.compile(
    r"^(bright|normal|dim)_(plain|cluttered)__", re.IGNORECASE
)


def _has_explicit_metadata(path: Path) -> bool:
    if _META_PREFIX_RE.match(path.name):
        return True
    parts = {p.lower() for p in path.parts}
    return bool(parts & set(VALID_LIGHTING)) or bool(parts & set(VALID_BACKGROUND))


def scan_real_test_directory(
    raw_dir: Path, label_map: Dict[int, str]
) -> pd.DataFrame:
    """Scan `<raw_dir>/<subject_id>/<label>/` into a sorted staging DataFrame."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Real-test raw directory not found: {raw_dir}")

    records: List[Dict[str, object]] = []
    for subject_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        if subject_dir.name.startswith(".") or subject_dir.name == "__MACOSX":
            continue
        subject_id = subject_dir.name.strip()
        for label_dir in sorted(p for p in subject_dir.iterdir() if p.is_dir()):
            if label_dir.name.startswith(".") or label_dir.name == "__MACOSX":
                continue
            label_id = resolve_label_id(label_dir.name, label_map)
            for img_path in sorted(label_dir.rglob("*")):
                if not img_path.is_file():
                    continue
                if img_path.name.startswith(".") or "__MACOSX" in img_path.parts:
                    continue
                if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                lighting, background = parse_lighting_background(img_path)
                records.append(
                    {
                        "source_path": str(img_path.resolve()),
                        "label_id": label_id,
                        "subject_id": subject_id,
                        "lighting": lighting,
                        "background": background,
                        "metadata_tagged": _has_explicit_metadata(img_path),
                    }
                )

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(f"No valid images found under {raw_dir}")

    return df.sort_values(
        by=["subject_id", "label_id", "source_path"]
    ).reset_index(drop=True)


def build_real_test(
    raw_dir: Path = DEFAULT_REAL_RAW_DIR,
    images_dir: Path = DEFAULT_REAL_IMAGES_DIR,
    manifest_path: Path = DEFAULT_REAL_MANIFEST,
    stats_path: Path = DEFAULT_REAL_STATS,
    raw_npz_path: Path = DEFAULT_REAL_RAW_NPZ,
    norm_npz_path: Path = DEFAULT_REAL_NORM_NPZ,
    max_side: Optional[int] = 640,
    min_detection_confidence: float = 0.5,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Standardize images, write manifest & stats, and export MediaPipe landmarks."""
    label_map = load_label_map(DEFAULT_LABELS_PATH)
    staging = scan_real_test_directory(raw_dir, label_map)

    # Clear previous standardized real_test JPEGs if rebuilding
    if images_dir.exists():
        for old in images_dir.glob("real_*.jpg"):
            old.unlink()
    images_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    tagged_flags: List[bool] = []

    for i, row in staging.iterrows():
        image_id = f"real_{i + 1:05d}"
        src = Path(str(row["source_path"]))
        dst = images_dir / f"{image_id}.jpg"
        _save_standardized_jpeg(src, dst, max_side=max_side)
        rel_filepath = dst.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        rows.append(
            {
                "image_id": image_id,
                "filepath": rel_filepath,
                "label_id": int(row["label_id"]),
                "split": "real_test",
                "subject_id": str(row["subject_id"]),
                "lighting": str(row["lighting"]).lower(),
                "background": str(row["background"]).lower(),
            }
        )
        tagged_flags.append(bool(row["metadata_tagged"]))

    manifest_df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    manifest_df["metadata_tagged"] = tagged_flags
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv(manifest_path, index=False)

    # Extract landmarks
    n = len(manifest_df)
    X_raw = np.zeros((n, LANDMARK_DIM), dtype=np.float32)
    X_norm = np.zeros((n, LANDMARK_DIM), dtype=np.float32)
    y = np.zeros((n,), dtype=np.int64)
    ids = np.empty((n,), dtype=object)
    hands = np.zeros((n,), dtype=np.int8)

    with HandLandmarkExtractor(
        static_image_mode=True,
        min_detection_confidence=min_detection_confidence,
    ) as extractor:
        for idx, row in manifest_df.iterrows():
            resolved = REPO_ROOT / str(row["filepath"])
            raw_vec, norm_vec, detected = extractor.extract(resolved)
            X_raw[idx] = raw_vec
            X_norm[idx] = norm_vec
            y[idx] = int(row["label_id"])
            ids[idx] = str(row["image_id"])
            hands[idx] = 1 if detected else 0

    np.savez_compressed(
        raw_npz_path,
        X_real_test=X_raw,
        y_real_test=y,
        id_real_test=ids.astype(str),
        hand_real_test=hands,
    )
    np.savez_compressed(
        norm_npz_path,
        X_real_test=X_norm,
        y_real_test=y.copy(),
        id_real_test=ids.astype(str).copy(),
        hand_real_test=hands.copy(),
    )

    # Compute summary stats
    cmd_mask = y != 7
    neg_mask = y == 7
    tagged_df = manifest_df[manifest_df["metadata_tagged"]]

    stats: Dict[str, object] = {
        "total_images": int(n),
        "unique_subjects": int(manifest_df["subject_id"].nunique()),
        "counts_by_subject": {
            str(k): int(v)
            for k, v in manifest_df["subject_id"].value_counts().sort_index().items()
        },
        "counts_by_class": {
            f"{lid}_{label_map[lid]}": int((manifest_df["label_id"] == lid).sum())
            for lid in sorted(label_map.keys())
        },
        "explicitly_tagged_images": int(len(tagged_df)),
        "tagged_lighting_counts": {
            k: int((tagged_df["lighting"] == k).sum()) for k in VALID_LIGHTING
        },
        "tagged_background_counts": {
            k: int((tagged_df["background"] == k).sum()) for k in VALID_BACKGROUND
        },
        "hand_detection": {
            "overall_rate": round(float(hands.mean()), 4),
            "commands_0_6_rate": round(float(hands[cmd_mask].mean()), 4),
            "negative_7_rate": round(float(hands[neg_mask].mean()), 4),
            "by_class": {
                f"{lid}_{label_map[lid]}": round(
                    float(hands[y == lid].mean()), 4
                )
                for lid in sorted(label_map.keys())
            },
        },
    }

    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    return manifest_df, stats


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build self-collected real-world test set manifest & landmarks."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_REAL_RAW_DIR)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_REAL_IMAGES_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_REAL_MANIFEST)
    parser.add_argument("--stats-out", type=Path, default=DEFAULT_REAL_STATS)
    parser.add_argument("--raw-npz", type=Path, default=DEFAULT_REAL_RAW_NPZ)
    parser.add_argument("--norm-npz", type=Path, default=DEFAULT_REAL_NORM_NPZ)
    parser.add_argument("--max-side", type=int, default=640)
    parser.add_argument("--min-detection-confidence", type=float, default=0.5)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    manifest_df, stats = build_real_test(
        raw_dir=args.raw_dir,
        images_dir=args.images_dir,
        manifest_path=args.manifest,
        stats_path=args.stats_out,
        raw_npz_path=args.raw_npz,
        norm_npz_path=args.norm_npz,
        max_side=None if args.max_side <= 0 else args.max_side,
        min_detection_confidence=args.min_detection_confidence,
    )
    print(f"Built real-world test set: {len(manifest_df)} images")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
