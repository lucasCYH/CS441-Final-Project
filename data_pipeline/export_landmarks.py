"""Batch-extract landmarks for the full dataset and export `.npz` feature bundles.

Reads `data_pipeline/manifest.csv` and produces:
- `data_pipeline/landmarks_raw.npz`
- `data_pipeline/landmarks_norm.npz`

Each `.npz` file contains the exact keys specified in Team_Division.md:
    X_train, y_train, id_train, hand_train
    X_val,   y_val,   id_val,   hand_val
    X_test,  y_test,  id_test,  hand_test
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from data_pipeline.build_manifest import (
    DEFAULT_LABELS_PATH,
    DEFAULT_MANIFEST_PATH,
    REPO_ROOT,
    VALID_SPLITS,
    load_label_map,
    validate_manifest,
)
from data_pipeline.extract_landmarks import (
    LANDMARK_DIM,
    HandLandmarkExtractor,
)

DEFAULT_RAW_NPZ = REPO_ROOT / "data_pipeline" / "landmarks_raw.npz"
DEFAULT_NORM_NPZ = REPO_ROOT / "data_pipeline" / "landmarks_norm.npz"

ExtractorFn = Callable[[Path], Tuple[np.ndarray, np.ndarray, bool]]


def _iter_progress(iterable, total: int, desc: str):
    try:
        from tqdm import tqdm

        return tqdm(iterable, total=total, desc=desc)
    except ImportError:
        return iterable


def export_landmarks_from_manifest(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    raw_npz_path: Path = DEFAULT_RAW_NPZ,
    norm_npz_path: Path = DEFAULT_NORM_NPZ,
    repo_root: Path = REPO_ROOT,
    extractor_fn: Optional[ExtractorFn] = None,
    min_detection_confidence: float = 0.5,
) -> Dict[str, Dict[str, float]]:
    """Run landmark extraction over all manifest rows and save raw/norm `.npz` files.

    Args:
        manifest_path: Path to `data_pipeline/manifest.csv`.
        raw_npz_path: Destination for `landmarks_raw.npz`.
        norm_npz_path: Destination for `landmarks_norm.npz`.
        repo_root: Repository root for resolving relative filepaths in the manifest.
        extractor_fn: Optional custom `(Path) -> (raw_vec, norm_vec, hand_detected)`
            callable (useful for unit tests without MediaPipe).
        min_detection_confidence: MediaPipe detection confidence threshold.

    Returns:
        Detection-rate summary dictionary per split.
    """
    df = pd.read_csv(manifest_path)

    raw_payload: Dict[str, np.ndarray] = {}
    norm_payload: Dict[str, np.ndarray] = {}
    detection_summary: Dict[str, Dict[str, float]] = {}

    def _run_with(fn: ExtractorFn) -> None:
        for split in VALID_SPLITS:
            sub = df[df["split"] == split].reset_index(drop=True)
            n = len(sub)
            X_raw = np.zeros((n, LANDMARK_DIM), dtype=np.float32)
            X_norm = np.zeros((n, LANDMARK_DIM), dtype=np.float32)
            y = np.zeros((n,), dtype=np.int64)
            ids = np.empty((n,), dtype=object)
            hands = np.zeros((n,), dtype=np.int8)

            rows_iter = _iter_progress(
                sub.iterrows(), total=n, desc=f"Extracting [{split}]"
            )
            for idx, row in rows_iter:
                fp = Path(str(row["filepath"]))
                resolved = fp if fp.is_absolute() else repo_root / fp
                raw_vec, norm_vec, hand_detected = fn(resolved)
                X_raw[idx] = np.asarray(raw_vec, dtype=np.float32)
                X_norm[idx] = np.asarray(norm_vec, dtype=np.float32)
                y[idx] = int(row["label_id"])
                ids[idx] = str(row["image_id"])
                hands[idx] = 1 if hand_detected else 0

            raw_payload[f"X_{split}"] = X_raw
            raw_payload[f"y_{split}"] = y
            raw_payload[f"id_{split}"] = ids.astype(str)
            raw_payload[f"hand_{split}"] = hands

            norm_payload[f"X_{split}"] = X_norm
            norm_payload[f"y_{split}"] = y.copy()
            norm_payload[f"id_{split}"] = ids.astype(str).copy()
            norm_payload[f"hand_{split}"] = hands.copy()

            det_rate = float(hands.mean()) if n > 0 else 0.0
            cmd_mask = y != 7
            cmd_det_rate = (
                float(hands[cmd_mask].mean()) if np.any(cmd_mask) else 0.0
            )
            neg_mask = y == 7
            neg_det_rate = (
                float(hands[neg_mask].mean()) if np.any(neg_mask) else 0.0
            )
            detection_summary[split] = {
                "count": float(n),
                "overall_hand_rate": round(det_rate, 4),
                "command_classes_hand_rate": round(cmd_det_rate, 4),
                "negative_class_hand_rate": round(neg_det_rate, 4),
            }

    if extractor_fn is not None:
        _run_with(extractor_fn)
    else:
        with HandLandmarkExtractor(
            static_image_mode=True,
            min_detection_confidence=min_detection_confidence,
        ) as extractor:
            _run_with(extractor.extract)

    raw_npz_path.parent.mkdir(parents=True, exist_ok=True)
    norm_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(raw_npz_path, **raw_payload)
    np.savez_compressed(norm_npz_path, **norm_payload)
    return detection_summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export raw and normalized hand landmark .npz bundles from manifest.csv."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--raw-out", type=Path, default=DEFAULT_RAW_NPZ)
    parser.add_argument("--norm-out", type=Path, default=DEFAULT_NORM_NPZ)
    parser.add_argument(
        "--min-detection-confidence",
        type=float,
        default=0.5,
        help="MediaPipe hand detection confidence threshold.",
    )
    parser.add_argument(
        "--skip-validate",
        action="store_true",
        help="Skip manifest validation before extraction.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not args.skip_validate:
        errors = validate_manifest(
            manifest_path=args.manifest,
            labels_path=DEFAULT_LABELS_PATH,
            repo_root=REPO_ROOT,
            check_files_exist=True,
        )
        if errors:
            print("Cannot export landmarks — manifest validation FAILED:")
            for err in errors:
                print(f"  - {err}")
            return 1

    summary = export_landmarks_from_manifest(
        manifest_path=args.manifest,
        raw_npz_path=args.raw_out,
        norm_npz_path=args.norm_out,
        repo_root=REPO_ROOT,
        min_detection_confidence=args.min_detection_confidence,
    )

    print(f"\nExported:\n  - {args.raw_out}\n  - {args.norm_out}\n")
    print("Hand detection summary:")
    for split, info in summary.items():
        print(
            f"  [{split}] n={int(info['count'])} | "
            f"overall={info['overall_hand_rate'] * 100:.1f}% | "
            f"commands(0-6)={info['command_classes_hand_rate'] * 100:.1f}% | "
            f"negative(7)={info['negative_class_hand_rate'] * 100:.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
