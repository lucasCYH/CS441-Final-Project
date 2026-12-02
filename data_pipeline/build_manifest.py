"""Build, validate, and summarize `data_pipeline/manifest.csv`.

Enforces the finalized contract in Team_Division.md:
    image_id,filepath,label_id,split,subject_id,lighting,background

Key guarantees:
- Strict subject-disjoint split: no `subject_id` (other than `"none"`) in `test`
  may appear in `train` or `val`, and `train` / `val` are also split by subject.
- Standardizes images into `data_pipeline/images/{train,val,test}/img_XXXXX.jpg`.
- Validates labels against `config/labels.json`.
- Exports dataset statistics (`data_pipeline/dataset_stats.json`).

Expected raw directory layout (if using `--raw-dir`):
    <raw_dir>/
      train_val/
        <subject_id>/
          <label_name_or_id>/
            *.jpg / *.png / *.jpeg / *.webp
      test/
        <subject_id>/
          <label_name_or_id>/
            *.jpg / *.png / *.jpeg / *.webp

Optional metadata tags in filenames (or subfolders):
    `<lighting>_<background>__<anything>.jpg`
    e.g., `dim_cluttered__001.jpg` -> lighting="dim", background="cluttered"
    Defaults to lighting="normal", background="plain" if omitted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LABELS_PATH = REPO_ROOT / "config" / "labels.json"
DEFAULT_RAW_DIR = REPO_ROOT / "data_pipeline" / "raw"
DEFAULT_IMAGES_DIR = REPO_ROOT / "data_pipeline" / "images"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "data_pipeline" / "manifest.csv"
DEFAULT_STATS_PATH = REPO_ROOT / "data_pipeline" / "dataset_stats.json"

MANIFEST_COLUMNS = [
    "image_id",
    "filepath",
    "label_id",
    "split",
    "subject_id",
    "lighting",
    "background",
]
VALID_SPLITS = ("train", "val", "test")
VALID_LIGHTING = ("bright", "normal", "dim")
VALID_BACKGROUND = ("plain", "cluttered")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
NO_SUBJECT_ID = "none"

_META_PREFIX_RE = re.compile(
    r"^(bright|normal|dim)_(plain|cluttered)__", re.IGNORECASE
)


def load_label_map(labels_path: Path = DEFAULT_LABELS_PATH) -> Dict[int, str]:
    """Load `{label_id: label_name}` from `config/labels.json`."""
    with open(labels_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {int(k): v["name"] for k, v in raw.items()}


def resolve_label_id(token: str, label_map: Dict[int, str]) -> int:
    """Resolve either an integer string ('0') or class name ('stop') to label_id."""
    cleaned = token.strip().lower()
    if cleaned.isdigit():
        lid = int(cleaned)
        if lid in label_map:
            return lid
    name_to_id = {name.lower(): lid for lid, name in label_map.items()}
    if cleaned in name_to_id:
        return name_to_id[cleaned]
    raise ValueError(
        f"Unknown label folder/token {token!r}. Valid IDs: {sorted(label_map.keys())}, "
        f"valid names: {list(name_to_id.keys())}"
    )


def parse_lighting_background(
    path: Path,
    default_lighting: str = "normal",
    default_background: str = "plain",
) -> Tuple[str, str]:
    """Infer lighting and background from filename prefix or parent folder names."""
    match = _META_PREFIX_RE.match(path.name)
    if match:
        return match.group(1).lower(), match.group(2).lower()

    lighting = default_lighting
    background = default_background
    for part in (p.lower() for p in path.parts):
        if part in VALID_LIGHTING:
            lighting = part
        if part in VALID_BACKGROUND:
            background = part
    return lighting, background


def scan_raw_directory(
    raw_dir: Path,
    label_map: Dict[int, str],
) -> pd.DataFrame:
    """Scan `<raw_dir>/{train_val,test}/<subject_id>/<label>/` into a staging table."""
    records: List[Dict[str, object]] = []
    if not raw_dir.exists():
        return pd.DataFrame(
            columns=[
                "source_path",
                "label_id",
                "pool",
                "subject_id",
                "lighting",
                "background",
            ]
        )

    for pool_name in ("train_val", "test"):
        pool_dir = raw_dir / pool_name
        if not pool_dir.exists():
            continue

        for subject_dir in sorted(p for p in pool_dir.iterdir() if p.is_dir()):
            subject_id = subject_dir.name.strip()
            for label_dir in sorted(p for p in subject_dir.iterdir() if p.is_dir()):
                label_id = resolve_label_id(label_dir.name, label_map)
                for img_path in sorted(label_dir.rglob("*")):
                    if not img_path.is_file():
                        continue
                    if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                        continue
                    lighting, background = parse_lighting_background(img_path)
                    records.append(
                        {
                            "source_path": str(img_path.resolve()),
                            "label_id": label_id,
                            "pool": pool_name,
                            "subject_id": subject_id,
                            "lighting": lighting,
                            "background": background,
                        }
                    )

    return pd.DataFrame(records)


def load_staging_csvs(csv_paths: Sequence[Path]) -> pd.DataFrame:
    """Load optional external staging CSVs (e.g., from HaGRID or Kaggle parsers).

    Required columns: `source_path`, `label_id`, `pool` (`train_val` or `test`),
    `subject_id`. Optional columns: `lighting`, `background`.
    """
    frames: List[pd.DataFrame] = []
    required = {"source_path", "label_id", "pool", "subject_id"}
    for path in csv_paths:
        df = pd.read_csv(path)
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Staging CSV {path} missing columns: {sorted(missing)}")
        if "lighting" not in df.columns:
            df["lighting"] = "normal"
        if "background" not in df.columns:
            df["background"] = "plain"
        frames.append(
            df[
                [
                    "source_path",
                    "label_id",
                    "pool",
                    "subject_id",
                    "lighting",
                    "background",
                ]
            ].copy()
        )
    if not frames:
        return pd.DataFrame(
            columns=[
                "source_path",
                "label_id",
                "pool",
                "subject_id",
                "lighting",
                "background",
            ]
        )
    return pd.concat(frames, ignore_index=True)


def assign_subject_disjoint_splits(
    staging_df: pd.DataFrame,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign `train`, `val`, and `test` splits with strict subject separation.

    - All rows with `pool == "test"` are assigned to `test`.
    - Raises `ValueError` if any non-`none` `subject_id` appears in both
      `train_val` and `test`.
    - Within `train_val`, splits subjects greedily (after seeded shuffle) so
      `val` gets approximately `val_ratio` of the images with zero subject overlap
      between `train` and `val`.
    - Rows with `subject_id == "none"` (empty background images) in `train_val`
      are split individually by `val_ratio`.
    """
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    df = staging_df.copy()
    df["subject_id"] = df["subject_id"].astype(str).str.strip()
    df["pool"] = df["pool"].astype(str).str.strip().str.lower()

    invalid_pools = set(df["pool"]) - {"train_val", "test"}
    if invalid_pools:
        raise ValueError(
            f"Invalid pool values {sorted(invalid_pools)}; expected 'train_val' or 'test'."
        )

    test_subjects = set(
        df.loc[
            (df["pool"] == "test") & (df["subject_id"] != NO_SUBJECT_ID),
            "subject_id",
        ]
    )
    trainval_subjects = set(
        df.loc[
            (df["pool"] == "train_val") & (df["subject_id"] != NO_SUBJECT_ID),
            "subject_id",
        ]
    )
    overlap = test_subjects & trainval_subjects
    if overlap:
        raise ValueError(
            "Subject leakage detected between train_val and test splits! "
            f"Overlapping subject_ids: {sorted(overlap)}"
        )

    splits = pd.Series(index=df.index, dtype="object")
    splits.loc[df["pool"] == "test"] = "test"

    rng = random.Random(seed)
    tv_named_mask = (df["pool"] == "train_val") & (df["subject_id"] != NO_SUBJECT_ID)
    tv_named = df.loc[tv_named_mask]

    if not tv_named.empty:
        subj_counts = tv_named["subject_id"].value_counts().to_dict()
        subjects = list(subj_counts.keys())
        rng.shuffle(subjects)

        if len(subjects) == 1:
            raise ValueError(
                "Only 1 subject found in train_val; at least 2 distinct subjects "
                "are required for a subject-disjoint train/val split."
            )

        target_val = max(1, int(round(len(tv_named) * val_ratio)))
        val_subjects: set[str] = set()
        val_count = 0

        # Class-aware seeding: for every class with >= 2 distinct subjects,
        # ensure at least 1 subject goes to val and at least 1 stays in train.
        train_reserved: set[str] = set()
        for lid, grp in tv_named.groupby("label_id"):
            cls_subjs = list(grp["subject_id"].unique())
            if len(cls_subjs) < 2:
                continue
            rng.shuffle(cls_subjs)
            if not any(s in val_subjects for s in cls_subjs):
                pick_val = next((s for s in cls_subjs if s not in train_reserved), cls_subjs[0])
                val_subjects.add(pick_val)
                val_count += subj_counts[pick_val]
            if not any(s not in val_subjects for s in cls_subjs):
                continue
            pick_train = next((s for s in cls_subjs if s not in val_subjects), None)
            if pick_train is not None:
                train_reserved.add(pick_train)

        # Fill remaining val budget with shuffled subjects (never taking reserved train subjects).
        for subj in subjects:
            if subj in val_subjects or subj in train_reserved:
                continue
            if len(val_subjects) == len(subjects) - 1:
                break
            if val_count < target_val:
                val_subjects.add(subj)
                val_count += subj_counts[subj]

        splits.loc[tv_named_mask & df["subject_id"].isin(val_subjects)] = "val"
        splits.loc[tv_named_mask & ~df["subject_id"].isin(val_subjects)] = "train"

    # Empty-background samples (subject_id == "none") have no person identity.
    tv_none_idx = df.index[
        (df["pool"] == "train_val") & (df["subject_id"] == NO_SUBJECT_ID)
    ].tolist()
    if tv_none_idx:
        rng.shuffle(tv_none_idx)
        n_val_none = int(round(len(tv_none_idx) * val_ratio))
        if len(tv_none_idx) > 1:
            n_val_none = max(1, min(len(tv_none_idx) - 1, n_val_none))
        val_none_set = set(tv_none_idx[:n_val_none])
        for idx in tv_none_idx:
            splits.loc[idx] = "val" if idx in val_none_set else "train"

    df["split"] = splits
    return df


def _save_standardized_jpeg(
    src_path: Path, dst_path: Path, max_side: Optional[int] = 640, quality: int = 92
) -> None:
    """Load an image, apply EXIF orientation, optionally resize, and save as RGB JPEG."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        if max_side is not None and max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        img.save(dst_path, format="JPEG", quality=quality)


def build_manifest(
    staging_df: pd.DataFrame,
    images_dir: Path = DEFAULT_IMAGES_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    repo_root: Path = REPO_ROOT,
    val_ratio: float = 0.2,
    seed: int = 42,
    max_side: Optional[int] = 640,
    copy_images: bool = True,
) -> pd.DataFrame:
    """Create standardized image folder and `manifest.csv` from a staging DataFrame."""
    if staging_df.empty:
        raise ValueError("No images found to build manifest.")

    assigned = assign_subject_disjoint_splits(
        staging_df, val_ratio=val_ratio, seed=seed
    )
    # Deterministic ordering: split -> label_id -> subject_id -> source_path
    split_order = {"train": 0, "val": 1, "test": 2}
    assigned["_split_rank"] = assigned["split"].map(split_order)
    assigned = assigned.sort_values(
        by=["_split_rank", "label_id", "subject_id", "source_path"]
    ).reset_index(drop=True)

    rows: List[Dict[str, object]] = []
    for i, row in assigned.iterrows():
        image_id = f"img_{i + 1:05d}"
        split = str(row["split"])
        src = Path(str(row["source_path"]))

        if copy_images:
            dst = images_dir / split / f"{image_id}.jpg"
            _save_standardized_jpeg(src, dst, max_side=max_side)
            try:
                rel_filepath = dst.resolve().relative_to(repo_root.resolve()).as_posix()
            except ValueError:
                rel_filepath = dst.resolve().as_posix()
        else:
            try:
                rel_filepath = src.resolve().relative_to(repo_root.resolve()).as_posix()
            except ValueError:
                rel_filepath = src.resolve().as_posix()

        rows.append(
            {
                "image_id": image_id,
                "filepath": rel_filepath,
                "label_id": int(row["label_id"]),
                "split": split,
                "subject_id": str(row["subject_id"]),
                "lighting": str(row["lighting"]).lower(),
                "background": str(row["background"]).lower(),
            }
        )

    manifest_df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv(manifest_path, index=False)
    return manifest_df


def validate_manifest(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    labels_path: Path = DEFAULT_LABELS_PATH,
    repo_root: Path = REPO_ROOT,
    check_files_exist: bool = True,
) -> List[str]:
    """Validate `manifest.csv` against all Role 1 schema & split rules.

    Returns a list of error messages (empty list means valid).
    """
    errors: List[str] = []
    if not manifest_path.exists():
        return [f"Manifest file not found: {manifest_path}"]

    df = pd.read_csv(manifest_path)
    label_map = load_label_map(labels_path)

    if list(df.columns) != MANIFEST_COLUMNS:
        errors.append(
            f"Column mismatch: expected {MANIFEST_COLUMNS}, got {list(df.columns)}"
        )
        return errors

    if df.empty:
        errors.append("Manifest has 0 rows.")
        return errors

    if df["image_id"].duplicated().any():
        dups = df.loc[df["image_id"].duplicated(), "image_id"].tolist()[:5]
        errors.append(f"Duplicate image_id values found (sample: {dups}).")

    bad_labels = set(df["label_id"].unique()) - set(label_map.keys())
    if bad_labels:
        errors.append(f"Invalid label_id values: {sorted(bad_labels)}")

    bad_splits = set(df["split"].unique()) - set(VALID_SPLITS)
    if bad_splits:
        errors.append(f"Invalid split values: {sorted(bad_splits)}")

    bad_lighting = set(df["lighting"].unique()) - set(VALID_LIGHTING)
    if bad_lighting:
        errors.append(f"Invalid lighting values: {sorted(bad_lighting)}")

    bad_bg = set(df["background"].unique()) - set(VALID_BACKGROUND)
    if bad_bg:
        errors.append(f"Invalid background values: {sorted(bad_bg)}")

    # Strict subject-disjoint checks (excluding 'none' for empty background).
    named = df[df["subject_id"].astype(str) != NO_SUBJECT_ID]
    test_subjs = set(named.loc[named["split"] == "test", "subject_id"].astype(str))
    train_subjs = set(named.loc[named["split"] == "train", "subject_id"].astype(str))
    val_subjs = set(named.loc[named["split"] == "val", "subject_id"].astype(str))

    leak_test_train = test_subjs & train_subjs
    leak_test_val = test_subjs & val_subjs
    leak_train_val = train_subjs & val_subjs
    if leak_test_train:
        errors.append(f"Subject leakage between test and train: {sorted(leak_test_train)}")
    if leak_test_val:
        errors.append(f"Subject leakage between test and val: {sorted(leak_test_val)}")
    if leak_train_val:
        errors.append(f"Subject leakage between train and val: {sorted(leak_train_val)}")

    if check_files_exist:
        missing_files: List[str] = []
        for fp in df["filepath"]:
            p = Path(str(fp))
            resolved = p if p.is_absolute() else repo_root / p
            if not resolved.exists():
                missing_files.append(str(fp))
        if missing_files:
            errors.append(
                f"{len(missing_files)} image files missing on disk "
                f"(first 5: {missing_files[:5]})."
            )

    return errors


def compute_dataset_stats(
    manifest_df: pd.DataFrame,
    label_map: Dict[int, str],
) -> Dict[str, object]:
    """Compute dataset summary statistics for reporting & sanity checks."""
    total = int(len(manifest_df))
    split_counts = {
        s: int((manifest_df["split"] == s).sum()) for s in VALID_SPLITS
    }

    unique_subjects_per_split: Dict[str, int] = {}
    for s in VALID_SPLITS:
        sub = manifest_df.loc[
            (manifest_df["split"] == s)
            & (manifest_df["subject_id"].astype(str) != NO_SUBJECT_ID),
            "subject_id",
        ]
        unique_subjects_per_split[s] = int(sub.nunique())

    class_by_split: Dict[str, Dict[str, int]] = {}
    for lid in sorted(label_map.keys()):
        name = f"{lid}_{label_map[lid]}"
        sub = manifest_df[manifest_df["label_id"] == lid]
        class_by_split[name] = {
            "train": int((sub["split"] == "train").sum()),
            "val": int((sub["split"] == "val").sum()),
            "test": int((sub["split"] == "test").sum()),
            "total": int(len(sub)),
        }

    neg_count = int((manifest_df["label_id"] == 7).sum())
    neg_ratio = round(neg_count / total, 4) if total > 0 else 0.0

    lighting_counts = {
        k: int((manifest_df["lighting"] == k).sum()) for k in VALID_LIGHTING
    }
    background_counts = {
        k: int((manifest_df["background"] == k).sum()) for k in VALID_BACKGROUND
    }

    return {
        "total_images": total,
        "split_counts": split_counts,
        "unique_subjects_per_split": unique_subjects_per_split,
        "class_by_split": class_by_split,
        "negative_class_ratio": neg_ratio,
        "negative_ratio_within_cap_30pct": neg_ratio <= 0.30,
        "lighting_counts": lighting_counts,
        "background_counts": background_counts,
    }


def format_stats_summary(stats: Dict[str, object]) -> str:
    """Format dataset statistics as a readable console/Markdown table."""
    lines = [
        f"Total images: {stats['total_images']}",
        f"Splits: {stats['split_counts']}",
        f"Unique subjects per split: {stats['unique_subjects_per_split']}",
        f"Negative class ratio (class 7): {stats['negative_class_ratio'] * 100:.1f}% "
        f"(cap <= 30%: {'OK' if stats['negative_ratio_within_cap_30pct'] else 'WARNING'})",
        f"Lighting: {stats['lighting_counts']}",
        f"Background: {stats['background_counts']}",
        "",
        "| Class | Train | Val | Test | Total |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for cls_name, counts in stats["class_by_split"].items():  # type: ignore[union-attr]
        lines.append(
            f"| {cls_name} | {counts['train']} | {counts['val']} | "
            f"{counts['test']} | {counts['total']} |"
        )
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and validate data_pipeline/manifest.csv with strict subject-disjoint splits."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Raw dataset directory containing train_val/ and test/ pools.",
    )
    parser.add_argument(
        "--staging-csv",
        type=Path,
        nargs="*",
        default=[],
        help="Optional additional staging CSV files to merge.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=DEFAULT_IMAGES_DIR,
        help="Output folder for standardized JPEG images.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Output path for manifest.csv.",
    )
    parser.add_argument(
        "--stats-out",
        type=Path,
        default=DEFAULT_STATS_PATH,
        help="Output path for dataset_stats.json.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Fraction of train_val images to allocate to val (subject-disjoint).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--max-side",
        type=int,
        default=640,
        help="Resize copied images so longest side <= max-side (0 disables resizing).",
    )
    parser.add_argument(
        "--no-copy",
        action="store_true",
        help="Reference source image paths directly instead of copying to data_pipeline/images/.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate an existing manifest.csv and print statistics.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    label_map = load_label_map(DEFAULT_LABELS_PATH)

    if not args.validate_only:
        frames: List[pd.DataFrame] = []
        raw_df = scan_raw_directory(args.raw_dir, label_map)
        if not raw_df.empty:
            frames.append(raw_df)
        if args.staging_csv:
            frames.append(load_staging_csvs(args.staging_csv))
        if not frames:
            raise SystemExit(
                f"No images found in {args.raw_dir} or --staging-csv. "
                "Place raw images under data_pipeline/raw/{train_val,test}/<subject_id>/<label>/."
            )

        staging_df = pd.concat(frames, ignore_index=True)
        max_side = None if args.max_side <= 0 else args.max_side
        manifest_df = build_manifest(
            staging_df=staging_df,
            images_dir=args.images_dir,
            manifest_path=args.manifest,
            repo_root=REPO_ROOT,
            val_ratio=args.val_ratio,
            seed=args.seed,
            max_side=max_side,
            copy_images=not args.no_copy,
        )
        print(f"Wrote {len(manifest_df)} rows to {args.manifest}")
    else:
        manifest_df = pd.read_csv(args.manifest)

    errors = validate_manifest(
        manifest_path=args.manifest,
        labels_path=DEFAULT_LABELS_PATH,
        repo_root=REPO_ROOT,
        check_files_exist=True,
    )
    if errors:
        print("Manifest validation FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1

    stats = compute_dataset_stats(manifest_df, label_map)
    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.stats_out, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print("Manifest validation PASSED.\n")
    print(format_stats_summary(stats))
    print(f"\nSaved stats to {args.stats_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
