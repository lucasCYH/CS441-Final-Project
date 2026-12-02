"""Unit and smoke tests for the Role 1 `data_pipeline` package."""

from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image

from data_pipeline.build_manifest import (
    DEFAULT_LABELS_PATH,
    MANIFEST_COLUMNS,
    assign_subject_disjoint_splits,
    build_manifest,
    compute_dataset_stats,
    load_label_map,
    scan_raw_directory,
    validate_manifest,
)
from data_pipeline.export_landmarks import export_landmarks_from_manifest
from data_pipeline.extract_landmarks import LANDMARK_DIM, normalize_landmarks
from data_pipeline.generate_negatives import (
    crop_background_patch,
    generate_corrupted_negatives,
)
from data_pipeline.import_hagrid import crop_no_gesture_hand, import_hagrid


def _make_dummy_image(path: Path, color=(120, 150, 200), size=(160, 120)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format="JPEG")


class TestNormalizeLandmarks(unittest.TestCase):
    def test_translation_and_scale_invariance(self) -> None:
        rng = np.random.default_rng(0)
        pts = rng.uniform(0.1, 0.9, size=(21, 3)).astype(np.float32)

        shifted_scaled = pts * 2.75 + np.array([3.5, -1.2, 0.8], dtype=np.float32)
        n1 = normalize_landmarks(pts.reshape(-1))
        n2 = normalize_landmarks(shifted_scaled.reshape(-1))

        self.assertEqual(n1.shape, (LANDMARK_DIM,))
        self.assertEqual(n1.dtype, np.float32)
        np.testing.assert_allclose(n1[:3], np.zeros(3), atol=1e-6)
        np.testing.assert_allclose(n1, n2, atol=1e-5)

    def test_orientation_is_preserved(self) -> None:
        # Index finger pointing right (+x) vs pointing left (-x)
        right_pts = np.zeros((21, 3), dtype=np.float32)
        right_pts[8] = [0.5, 0.0, 0.0]  # index fingertip right

        left_pts = np.zeros((21, 3), dtype=np.float32)
        left_pts[8] = [-0.5, 0.0, 0.0]  # index fingertip left

        n_right = normalize_landmarks(right_pts)
        n_left = normalize_landmarks(left_pts)

        self.assertGreater(n_right[8 * 3], 0.9)
        self.assertLess(n_left[8 * 3], -0.9)

    def test_zero_vector_fallback(self) -> None:
        zeros = np.zeros(LANDMARK_DIM, dtype=np.float32)
        out = normalize_landmarks(zeros)
        np.testing.assert_array_equal(out, zeros)


class TestManifestAndExport(unittest.TestCase):
    def test_subject_leakage_raises(self) -> None:
        staging = pd.DataFrame(
            [
                {
                    "source_path": "/tmp/a.jpg",
                    "label_id": 0,
                    "pool": "train_val",
                    "subject_id": "person_1",
                    "lighting": "normal",
                    "background": "plain",
                },
                {
                    "source_path": "/tmp/b.jpg",
                    "label_id": 0,
                    "pool": "test",
                    "subject_id": "person_1",
                    "lighting": "normal",
                    "background": "plain",
                },
            ]
        )
        with self.assertRaises(ValueError):
            assign_subject_disjoint_splits(staging)

    def test_end_to_end_manifest_validate_and_export(self) -> None:
        label_map = load_label_map(DEFAULT_LABELS_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            images_dir = root / "images"
            manifest_path = root / "manifest.csv"
            raw_npz = root / "landmarks_raw.npz"
            norm_npz = root / "landmarks_norm.npz"

            # Create synthetic raw dataset: 3 train_val subjects + 1 empty bg + 1 test subject
            for subj in ("kaggle_001", "kaggle_002", "kaggle_003"):
                for lname in ("stop", "forward", "no_or_other_gesture"):
                    _make_dummy_image(
                        raw_dir / "train_val" / subj / lname / "bright_plain__01.jpg"
                    )
            _make_dummy_image(
                raw_dir / "train_val" / "none" / "no_or_other_gesture" / "dim_cluttered__01.jpg"
            )
            _make_dummy_image(
                raw_dir / "train_val" / "none" / "no_or_other_gesture" / "dim_cluttered__02.jpg"
            )
            for lname in ("stop", "forward", "no_or_other_gesture"):
                _make_dummy_image(
                    raw_dir / "test" / "member_01" / lname / "normal_cluttered__01.jpg"
                )

            staging_df = scan_raw_directory(raw_dir, label_map)
            self.assertEqual(len(staging_df), 14)

            manifest_df = build_manifest(
                staging_df=staging_df,
                images_dir=images_dir,
                manifest_path=manifest_path,
                repo_root=root,
                val_ratio=0.33,
                seed=7,
            )
            self.assertEqual(list(manifest_df.columns), MANIFEST_COLUMNS)

            errors = validate_manifest(
                manifest_path=manifest_path,
                labels_path=DEFAULT_LABELS_PATH,
                repo_root=root,
                check_files_exist=True,
            )
            self.assertEqual(errors, [])

            stats = compute_dataset_stats(manifest_df, label_map)
            self.assertEqual(stats["total_images"], 14)
            self.assertEqual(stats["unique_subjects_per_split"]["test"], 1)  # type: ignore[index]

            # Mock extractor to test .npz schema and shapes without mediapipe
            def mock_extract(img_path: Path):
                vec = np.linspace(0.1, 0.9, LANDMARK_DIM, dtype=np.float32)
                if "none" in img_path.name:
                    return (
                        np.zeros(LANDMARK_DIM, dtype=np.float32),
                        np.zeros(LANDMARK_DIM, dtype=np.float32),
                        False,
                    )
                return vec, normalize_landmarks(vec), True

            summary = export_landmarks_from_manifest(
                manifest_path=manifest_path,
                raw_npz_path=raw_npz,
                norm_npz_path=norm_npz,
                repo_root=root,
                extractor_fn=mock_extract,
            )
            self.assertEqual(set(summary.keys()), {"train", "val", "test"})

            expected_keys = {
                "X_train", "y_train", "id_train", "hand_train",
                "X_val", "y_val", "id_val", "hand_val",
                "X_test", "y_test", "id_test", "hand_test",
            }
            with np.load(raw_npz, allow_pickle=False) as d_raw, np.load(
                norm_npz, allow_pickle=False
            ) as d_norm:
                self.assertEqual(set(d_raw.files), expected_keys)
                self.assertEqual(set(d_norm.files), expected_keys)
                total_exported = (
                    len(d_raw["y_train"]) + len(d_raw["y_val"]) + len(d_raw["y_test"])
                )
                self.assertEqual(total_exported, 14)
                self.assertEqual(d_norm["X_test"].shape, (3, LANDMARK_DIM))


class TestNegativeGenerators(unittest.TestCase):
    def test_crop_background_and_corrupt_hands(self) -> None:
        img = Image.new("RGB", (320, 240), color=(80, 120, 160))
        patch = crop_background_patch(
            img,
            normalized_bboxes=[[0.4, 0.4, 0.2, 0.2]],
            rng=random.Random(1),
        )
        self.assertIsNotNone(patch)
        assert patch is not None
        self.assertGreaterEqual(patch.size[0], 32)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "in"
            out_dir = root / "out"
            for i in range(3):
                _make_dummy_image(src_dir / "subj_1" / "no_or_other_gesture" / f"p{i}.jpg")
            n = generate_corrupted_negatives(src_dir, out_dir, max_images=3, seed=42)
            self.assertEqual(n, 3)
            self.assertEqual(len(list(out_dir.rglob("*.jpg"))), 3)

    def test_import_hagrid_and_no_gesture_crop(self) -> None:
        img = Image.new("RGB", (320, 240), color=(90, 110, 130))
        crop = crop_no_gesture_hand(
            img,
            bboxes=[[0.05, 0.6, 0.2, 0.25], [0.65, 0.2, 0.2, 0.25]],
            labels=["no_gesture", "like"],
        )
        self.assertIsNotNone(crop)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hagrid_root = root / "hagrid"
            raw_out = root / "raw"
            ann = {}
            for cls_name in ("stop", "palm", "one", "fist", "like", "dislike", "peace", "mute"):
                for i in range(4):
                    uid = f"{cls_name}_{i}"
                    _make_dummy_image(hagrid_root / f"train_val_{cls_name}" / f"{uid}.jpg", size=(320, 240))
                    ann[uid] = {
                        "user_id": f"user_{i % 2}",
                        "bboxes": [[0.05, 0.6, 0.2, 0.25], [0.65, 0.2, 0.2, 0.25]],
                        "labels": ["no_gesture", cls_name],
                    }

            counts = import_hagrid(
                images_root=hagrid_root,
                annotations=ann,
                raw_dir=raw_out,
                per_class=4,
                neg_ratio=1.5,
                seed=42,
            )
            self.assertEqual(counts["stop"], 4)
            self.assertEqual(counts["forward"], 4)
            self.assertGreater(counts["neg_hard"], 0)
            self.assertGreater(counts["neg_relaxed_crop"], 0)
            self.assertGreater(counts["neg_empty_bg"], 0)
            # Ensure mute was skipped
            mute_files = list(raw_out.rglob("*mute*"))
            self.assertEqual(mute_files, [])


if __name__ == "__main__":
    unittest.main()
