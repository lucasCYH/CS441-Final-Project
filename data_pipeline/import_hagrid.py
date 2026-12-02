"""Import and curate HaGRID (e.g., `cj-mills/hagrid-sample-30k-384p`) for Role 1.

Maps HaGRID classes into `data_pipeline/raw/train_val/<subject_id>/<label_name>/`
following our finalized `config/labels.json`:
    0 (stop)                <- stop (50%) + palm (50%)
    1 (forward)             <- one
    2 (backward)            <- fist
    5 (speed_up)            <- like
    6 (slow_down)           <- dislike
    7 (no_or_other_gesture) <-
        ~40% hard negatives: peace, peace_inverted, ok, rock, call,
                             three, three2, four, two_up, two_up_inverted
        ~25% relaxed hands:  cropped from `no_gesture` bboxes (excluding active hand)
        ~20% empty bg:       cropped avoiding all hand bboxes (subject_id='none')
        ~15% partial/blur:   corrupted variants of hard negatives (same subject_id)

Explicitly skipped classes (to avoid landmark/label ambiguity):
    - `mute`          (index finger up near lips -> collides with `1: forward` after wrist normalization)
    - `stop_inverted` (back-of-hand open palm -> ambiguous with `0: stop`)

Note: Classes `3: left` and `4: right` are NOT in HaGRID v1 and must be added
separately (from another dataset or teammate static photos).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import shutil
from typing import Dict, List, Optional, Sequence, Tuple
import zipfile

from PIL import Image

from data_pipeline.build_manifest import DEFAULT_RAW_DIR, REPO_ROOT
from data_pipeline.generate_negatives import (
    crop_background_patch,
    make_motion_blur,
    make_occluded_hand,
    make_partial_crop,
)

HF_REPO_ID = "cj-mills/hagrid-sample-30k-384p"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

COMMAND_MAP: Dict[str, List[str]] = {
    "stop": ["stop", "palm"],
    "forward": ["one"],
    "backward": ["fist"],
    "speed_up": ["like"],
    "slow_down": ["dislike"],
}

HARD_NEGATIVE_CLASSES: Tuple[str, ...] = (
    "peace",
    "peace_inverted",
    "ok",
    "rock",
    "call",
    "three",
    "three2",
    "four",
    "two_up",
    "two_up_inverted",
)

SKIPPED_CLASSES = {"mute", "stop_inverted"}


def _short_subject_id(user_id: Optional[str]) -> str:
    if not user_id:
        return "hagrid_unknown"
    return f"hagrid_{str(user_id)[:10]}"


def load_hagrid_annotations(
    ann_source: Path,
    splits_priority: Sequence[str] = ("ann_train_val", "ann_subsample", "ann_test"),
) -> Dict[str, dict]:
    """Load HaGRID annotation JSONs from either a directory or a `.zip` archive.

    Returns a dictionary `{image_uuid: metadata_dict}` containing `bboxes`,
    `labels`, and `user_id`.
    """
    merged: Dict[str, dict] = {}

    if ann_source.is_file() and ann_source.suffix.lower() == ".zip":
        with zipfile.ZipFile(ann_source) as zf:
            names = zf.namelist()
            for prefix in splits_priority:
                matching = [
                    n for n in names if n.startswith(f"{prefix}/") and n.endswith(".json")
                ]
                for entry in matching:
                    data = json.loads(zf.read(entry))
                    for img_id, meta in data.items():
                        merged.setdefault(img_id, meta)
            # Fallback if zip has flat JSONs
            if not merged:
                for entry in names:
                    if entry.endswith(".json"):
                        data = json.loads(zf.read(entry))
                        if isinstance(data, dict):
                            for img_id, meta in data.items():
                                if isinstance(meta, dict) and "bboxes" in meta:
                                    merged.setdefault(img_id, meta)
    elif ann_source.is_dir():
        json_files = sorted(ann_source.rglob("*.json"))
        for jf in json_files:
            with open(jf, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                for img_id, meta in data.items():
                    if isinstance(meta, dict) and "bboxes" in meta:
                        merged.setdefault(img_id, meta)
    else:
        raise FileNotFoundError(f"Annotation source not found: {ann_source}")

    return merged


def crop_no_gesture_hand(
    image: Image.Image,
    bboxes: Sequence[Sequence[float]],
    labels: Sequence[str],
    pad_ratio: float = 0.6,
    min_bbox_px: int = 40,
    min_crop_px: int = 80,
) -> Optional[Image.Image]:
    """Crop the `no_gesture` hand region while excluding any active command hand bbox."""
    width, height = image.size
    no_gest_boxes: List[Tuple[float, float, float, float]] = []
    other_boxes: List[Tuple[float, float, float, float]] = []

    for bbox, lbl in zip(bboxes, labels):
        if len(bbox) != 4:
            continue
        x, y, w, h = bbox
        px_box = (x * width, y * height, (x + w) * width, (y + h) * height)
        if lbl == "no_gesture":
            no_gest_boxes.append(px_box)
        else:
            other_boxes.append(px_box)

    if not no_gest_boxes:
        return None

    for x1, y1, x2, y2 in no_gest_boxes:
        bw = x2 - x1
        bh = y2 - y1
        if bw < min_bbox_px or bh < min_bbox_px:
            continue

        cx1 = max(0.0, x1 - bw * pad_ratio)
        cy1 = max(0.0, y1 - bh * pad_ratio)
        cx2 = min(float(width), x2 + bw * pad_ratio)
        cy2 = min(float(height), y2 + bh * pad_ratio)

        # Ensure the padded crop does not intersect any active gesture hand.
        overlaps_other = False
        for ox1, oy1, ox2, oy2 in other_boxes:
            if not (cx2 <= ox1 or ox2 <= cx1 or cy2 <= oy1 or oy2 <= cy1):
                overlaps_other = True
                break

        if overlaps_other:
            # Fall back to tight unpadded bbox if padding touched the active hand.
            cx1, cy1, cx2, cy2 = max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)
            for ox1, oy1, ox2, oy2 in other_boxes:
                if not (cx2 <= ox1 or ox2 <= cx1 or cy2 <= oy1 or oy2 <= cy1):
                    overlaps_other = True
                    break
            else:
                overlaps_other = False

        if not overlaps_other and (cx2 - cx1) >= min_crop_px and (cy2 - cy1) >= min_crop_px:
            return image.crop((int(cx1), int(cy1), int(cx2), int(cy2))).convert("RGB")

    return None


def _find_class_images(images_root: Path) -> Dict[str, List[Path]]:
    """Index local HaGRID images by class name (handles `train_val_<cls>/` or `<cls>/`)."""
    by_class: Dict[str, List[Path]] = {}
    for p in sorted(images_root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        folder = p.parent.name.lower()
        for prefix in ("train_val_", "subsample_", "test_"):
            if folder.startswith(prefix):
                folder = folder[len(prefix) :]
                break
        by_class.setdefault(folder, []).append(p)
    return by_class


def download_from_huggingface(
    repo_id: str, cache_dir: Path
) -> Tuple[Path, Optional[Path]]:
    """Download HaGRID sample dataset from Hugging Face into `cache_dir`.

    Returns `(images_root, annotations_dir_or_none)`.
    """
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    repo_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    zip_files = [f for f in repo_files if f.endswith(".zip")]

    if zip_files:
        extracted_dir = cache_dir / "extracted"
        if not extracted_dir.exists() or not any(extracted_dir.iterdir()):
            extracted_dir.mkdir(parents=True, exist_ok=True)
            for zname in zip_files:
                print(f"Downloading {zname} from Hugging Face ({repo_id})...")
                local_zip = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=zname,
                        repo_type="dataset",
                        local_dir=str(cache_dir),
                    )
                )
                print(f"Extracting {local_zip.name}...")
                with zipfile.ZipFile(local_zip) as zf:
                    zf.extractall(extracted_dir)
        ann_dirs = [p for p in extracted_dir.rglob("ann_*") if p.is_dir()]
        return extracted_dir, (ann_dirs[0].parent if ann_dirs else extracted_dir)

    # Otherwise download repo snapshot or fall back to datasets.load_dataset
    print(f"Downloading snapshot of {repo_id} from Hugging Face...")
    snap_dir = Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(cache_dir / "snapshot"),
        )
    )
    img_candidates = list(snap_dir.rglob("*.jpg")) + list(snap_dir.rglob("*.png"))
    if img_candidates:
        return snap_dir, snap_dir

    # Parquet-backed dataset: materialize images via `datasets`
    from datasets import load_dataset

    print(f"Materializing Parquet dataset via datasets.load_dataset({repo_id!r})...")
    ds = load_dataset(repo_id)
    out_img_root = cache_dir / "hf_materialized"
    out_img_root.mkdir(parents=True, exist_ok=True)
    for split_name, split_ds in ds.items():
        label_feat = split_ds.features.get("label")
        names = getattr(label_feat, "names", None)
        for i, row in enumerate(split_ds):
            lbl_val = row.get("label")
            cls_name = (
                names[lbl_val]
                if (names is not None and isinstance(lbl_val, int))
                else str(lbl_val)
            )
            cls_dir = out_img_root / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            img = row["image"]
            img_id = row.get("image_id") or row.get("id") or f"{split_name}_{i:06d}"
            img.convert("RGB").save(cls_dir / f"{img_id}.jpg", format="JPEG", quality=92)
    return out_img_root, None


def _populate_pool(
    pool: str,
    by_class: Dict[str, List[Path]],
    annotations: Dict[str, dict],
    raw_dir: Path,
    per_class: int,
    neg_ratio: float,
    rng: random.Random,
    exclude_subjects: set[str],
) -> Tuple[Dict[str, int], set[str]]:
    """Sample one balanced pool ('train_val' or 'test'), strictly excluding `exclude_subjects`."""
    used_subjects: set[str] = set()
    counts: Dict[str, int] = {
        "stop": 0,
        "forward": 0,
        "backward": 0,
        "speed_up": 0,
        "slow_down": 0,
        "neg_hard": 0,
        "neg_relaxed_crop": 0,
        "neg_empty_bg": 0,
        "neg_corrupted": 0,
    }

    def _allowed(img_path: Path) -> Tuple[bool, str]:
        meta = annotations.get(img_path.stem, {})
        subj = _short_subject_id(meta.get("user_id"))
        if subj in exclude_subjects:
            return False, subj
        return True, subj

    # 1. Command classes (0, 1, 2, 5, 6)
    for target_label, src_classes in COMMAND_MAP.items():
        quota_each = max(1, per_class // len(src_classes))
        for src_cls in src_classes:
            candidates = [p for p in by_class.get(src_cls, []) if _allowed(p)[0]]
            rng.shuffle(candidates)
            for img_path in candidates[:quota_each]:
                _, subj = _allowed(img_path)
                used_subjects.add(subj)
                dst_dir = raw_dir / pool / subj / target_label
                dst_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img_path, dst_dir / f"{src_cls}__{img_path.name}")
                counts[target_label] += 1

    # 2. Negative class (7: no_or_other_gesture) following Team_Division.md composition
    neg_total = int(round(per_class * neg_ratio))
    n_hard = int(round(neg_total * 0.40))
    n_relaxed = int(round(neg_total * 0.25))
    n_bg = int(round(neg_total * 0.20))
    n_corrupt = max(0, neg_total - n_hard - n_relaxed - n_bg)

    # 2a. Hard negatives (~40%)
    avail_hard = [c for c in HARD_NEGATIVE_CLASSES if c in by_class and by_class[c]]
    hard_saved_records: List[Tuple[Path, str]] = []
    if avail_hard:
        per_hard = max(1, (n_hard + len(avail_hard) - 1) // len(avail_hard))
        for hcls in avail_hard:
            candidates = [p for p in by_class[hcls] if _allowed(p)[0]]
            rng.shuffle(candidates)
            for img_path in candidates[:per_hard]:
                if counts["neg_hard"] >= n_hard:
                    break
                _, subj = _allowed(img_path)
                used_subjects.add(subj)
                dst_dir = raw_dir / pool / subj / "no_or_other_gesture"
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst_file = dst_dir / f"hard_{hcls}__{img_path.name}"
                shutil.copy2(img_path, dst_file)
                hard_saved_records.append((dst_file, subj))
                counts["neg_hard"] += 1

    # Gather pool of allowed annotated images for relaxed-hand and empty-bg crops
    all_imgs = [
        p
        for cls_name, paths in by_class.items()
        if cls_name not in SKIPPED_CLASSES
        for p in paths
        if _allowed(p)[0]
    ]
    rng.shuffle(all_imgs)

    # 2b. Relaxed / non-gesturing hand crops (~25%)
    for img_path in all_imgs:
        if counts["neg_relaxed_crop"] >= n_relaxed:
            break
        meta = annotations.get(img_path.stem)
        if not meta or "no_gesture" not in meta.get("labels", []):
            continue
        subj = _short_subject_id(meta.get("user_id"))
        with Image.open(img_path) as img:
            crop = crop_no_gesture_hand(img, meta.get("bboxes", []), meta.get("labels", []))
            if crop is None:
                continue
            used_subjects.add(subj)
            dst_dir = raw_dir / pool / subj / "no_or_other_gesture"
            dst_dir.mkdir(parents=True, exist_ok=True)
            crop.save(dst_dir / f"relaxed__{img_path.stem}.jpg", format="JPEG", quality=90)
            counts["neg_relaxed_crop"] += 1

    # 2c. Empty background crops (~20%) avoiding all hand bboxes -> subject_id='none'
    rng.shuffle(all_imgs)
    for img_path in all_imgs:
        if counts["neg_empty_bg"] >= n_bg:
            break
        meta = annotations.get(img_path.stem)
        if not meta or not meta.get("bboxes"):
            continue
        with Image.open(img_path) as img:
            patch = crop_background_patch(img, meta["bboxes"], rng=rng)
            if patch is None:
                continue
            dst_dir = raw_dir / pool / "none" / "no_or_other_gesture"
            dst_dir.mkdir(parents=True, exist_ok=True)
            patch.save(
                dst_dir / f"emptybg__{pool}_{counts['neg_empty_bg'] + 1:05d}.jpg",
                format="JPEG",
                quality=90,
            )
            counts["neg_empty_bg"] += 1

    # 2d. Partial / motion-blurred / occluded hands (~15%) from hard negatives
    corrupt_fns = [
        ("partial", make_partial_crop),
        ("blur", make_motion_blur),
        ("occluded", make_occluded_hand),
    ]
    rng.shuffle(hard_saved_records)
    for idx, (src_file, subj) in enumerate(hard_saved_records):
        if counts["neg_corrupted"] >= n_corrupt:
            break
        tag, fn = corrupt_fns[idx % len(corrupt_fns)]
        dst_dir = raw_dir / pool / subj / "no_or_other_gesture"
        dst_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(src_file) as img:
            out = fn(img, rng)
            out.save(
                dst_dir / f"corrupt_{tag}__{src_file.stem}.jpg",
                format="JPEG",
                quality=90,
            )
            counts["neg_corrupted"] += 1

    return counts, used_subjects


def import_hagrid(
    images_root: Path,
    annotations: Dict[str, dict],
    raw_dir: Path = DEFAULT_RAW_DIR,
    per_class: int = 800,
    test_per_class: int = 0,
    neg_ratio: float = 1.3,
    seed: int = 42,
    clean_existing_hagrid: bool = False,
) -> Dict[str, int]:
    """Curate HaGRID images into `raw_dir/train_val/` (and optional subject-disjoint `raw_dir/test/`)."""
    rng = random.Random(seed)
    by_class = _find_class_images(images_root)
    if not by_class:
        raise RuntimeError(f"No images found under {images_root}")

    if clean_existing_hagrid:
        for pool in ("train_val", "test"):
            pool_dir = raw_dir / pool
            if pool_dir.exists():
                for child in pool_dir.iterdir():
                    if child.is_dir() and (
                        child.name.startswith("hagrid_") or child.name == "none"
                    ):
                        shutil.rmtree(child)

    tv_counts, tv_subjects = _populate_pool(
        pool="train_val",
        by_class=by_class,
        annotations=annotations,
        raw_dir=raw_dir,
        per_class=per_class,
        neg_ratio=neg_ratio,
        rng=rng,
        exclude_subjects=set(),
    )

    if test_per_class > 0:
        test_counts, _ = _populate_pool(
            pool="test",
            by_class=by_class,
            annotations=annotations,
            raw_dir=raw_dir,
            per_class=test_per_class,
            neg_ratio=neg_ratio,
            rng=rng,
            exclude_subjects=tv_subjects,
        )
        for k, v in test_counts.items():
            tv_counts[f"test_{k}"] = v

    return tv_counts


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download/import HaGRID Sample 30k into data_pipeline/raw/."
    )
    parser.add_argument(
        "--hf-repo",
        default=HF_REPO_ID,
        help=f"Hugging Face dataset repo ID (default: {HF_REPO_ID}).",
    )
    parser.add_argument(
        "--local-images-dir",
        type=Path,
        default=None,
        help="Optional local folder containing already-downloaded HaGRID images.",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=REPO_ROOT / "archive.zip",
        help="Path to HaGRID annotations folder or .zip (defaults to archive.zip if present).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=REPO_ROOT / "data_pipeline" / "raw" / "_hagrid_cache",
        help="Where to download/extract the Hugging Face archive.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Destination raw folder for build_manifest.py.",
    )
    parser.add_argument(
        "--per-class",
        type=int,
        default=800,
        help="Target train_val images per command class (0, 1, 2, 5, 6).",
    )
    parser.add_argument(
        "--test-per-class",
        type=int,
        default=0,
        help="Target subject-disjoint test images per command class from unseen HaGRID users.",
    )
    parser.add_argument(
        "--neg-ratio",
        type=float,
        default=1.3,
        help="Class 7 size relative to per-class (recommended 1.2 - 1.5).",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove previously imported hagrid_* / none folders before importing.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.local_images_dir is not None:
        images_root = args.local_images_dir
        hf_ann_dir = None
    else:
        images_root, hf_ann_dir = download_from_huggingface(
            repo_id=args.hf_repo, cache_dir=args.cache_dir
        )

    ann_source = None
    if args.annotations is not None and args.annotations.exists():
        ann_source = args.annotations
    elif hf_ann_dir is not None and hf_ann_dir.exists():
        ann_source = hf_ann_dir

    annotations: Dict[str, dict] = {}
    if ann_source is not None:
        print(f"Loading HaGRID annotations from {ann_source}...")
        annotations = load_hagrid_annotations(ann_source)
        print(f"Loaded {len(annotations):,} annotation entries.")
    else:
        print("[WARNING] No annotation JSONs found; user_id and bbox crops will be skipped.")

    counts = import_hagrid(
        images_root=images_root,
        annotations=annotations,
        raw_dir=args.raw_dir,
        per_class=args.per_class,
        test_per_class=args.test_per_class,
        neg_ratio=args.neg_ratio,
        seed=args.seed,
        clean_existing_hagrid=args.clean,
    )

    neg_sum = (
        counts["neg_hard"]
        + counts["neg_relaxed_crop"]
        + counts["neg_empty_bg"]
        + counts["neg_corrupted"]
    )
    print("\nHaGRID import complete [train_val]:")
    for k in ("stop", "forward", "backward", "speed_up", "slow_down"):
        print(f"  {k:20s}: {counts[k]}")
    print(f"  {'no_or_other_gesture':20s}: {neg_sum} "
          f"(hard={counts['neg_hard']}, relaxed={counts['neg_relaxed_crop']}, "
          f"bg={counts['neg_empty_bg']}, corrupt={counts['neg_corrupted']})")

    if args.test_per_class > 0:
        t_neg_sum = (
            counts["test_neg_hard"]
            + counts["test_neg_relaxed_crop"]
            + counts["test_neg_empty_bg"]
            + counts["test_neg_corrupted"]
        )
        print("\nHaGRID import complete [test — strictly unseen user_ids]:")
        for k in ("stop", "forward", "backward", "speed_up", "slow_down"):
            print(f"  {k:20s}: {counts[f'test_{k}']}")
        print(f"  {'no_or_other_gesture':20s}: {t_neg_sum} "
              f"(hard={counts['test_neg_hard']}, relaxed={counts['test_neg_relaxed_crop']}, "
              f"bg={counts['test_neg_empty_bg']}, corrupt={counts['test_neg_corrupted']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
