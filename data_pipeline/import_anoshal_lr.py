"""Import `left` and `right` RGB images from the Kaggle `anoshal` dataset.

Removes the OpenCV blue ROI border (default 8 px on all four sides), samples
balanced left-hand (0..499) and right-hand (500..999) subsets, and writes
standardized JPEGs into `data_pipeline/raw/train_val/` with accurate metadata
(`normal_plain__...jpg`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import re
import shutil
from typing import Dict, List, Optional, Sequence

from PIL import Image

from data_pipeline.build_manifest import DEFAULT_RAW_DIR, REPO_ROOT

DEFAULT_ANOSHAL_RGB_DIR = (
    REPO_ROOT
    / "data_pipeline"
    / "raw"
    / "_kaggle_cache"
    / "datasets"
    / "anoshal"
    / "hand-gesture-recognition-dataset-one-hand"
    / "versions"
    / "1"
    / "Dataset_RGB"
    / "Dataset_RGB"
)

_NUM_RE = re.compile(r"(\d+)")


def _numeric_index(path: Path) -> int:
    m = _NUM_RE.search(path.stem)
    return int(m.group(1)) if m else 0


def crop_border(image: Image.Image, border_px: int = 8) -> Image.Image:
    """Remove fixed-width border pixels from all four edges."""
    w, h = image.size
    if border_px <= 0 or w <= 2 * border_px or h <= 2 * border_px:
        return image.convert("RGB")
    return image.crop((border_px, border_px, w - border_px, h - border_px)).convert("RGB")


def import_anoshal_left_right(
    rgb_dir: Path = DEFAULT_ANOSHAL_RGB_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    per_class: int = 800,
    test_per_class: int = 0,
    border_px: int = 8,
    num_buckets: int = 5,
    swap_lr: bool = True,
    seed: int = 42,
    clean: bool = True,
) -> Dict[str, int]:
    """Import border-cropped `left` and `right` images into `raw_dir/train_val/` (and optional `raw_dir/test/`).

    When `swap_lr=True` (default), maps Anoshal's mirrored-webcam folders to the
    unmirrored robot-camera perspective (user's own left/right):
        anoshal/right (points image-right) -> target `left`  (user's left)
        anoshal/left  (points image-left)  -> target `right` (user's right)
    """
    if not rgb_dir.exists():
        raise FileNotFoundError(f"Anoshal Dataset_RGB directory not found: {rgb_dir}")

    if clean:
        for pool in ("train_val", "test"):
            pool_dir = raw_dir / pool
            if pool_dir.exists():
                for child in pool_dir.iterdir():
                    if child.is_dir() and child.name.startswith("kaggle_anoshal_"):
                        shutil.rmtree(child)

    rng = random.Random(seed)
    counts: Dict[str, int] = {
        "train_val_left": 0,
        "train_val_right": 0,
        "test_left": 0,
        "test_right": 0,
    }
    src_to_target = (
        {"right": "left", "left": "right"} if swap_lr else {"left": "left", "right": "right"}
    )

    for src_cls, target_cls in src_to_target.items():
        cls_dir = rgb_dir / src_cls
        all_files = sorted(
            (p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}),
            key=_numeric_index,
        )
        if not all_files:
            raise RuntimeError(f"No images found in {cls_dir}")

        # Split evenly across first half (0..499) and second half (500..999)
        # so left-hand and right-hand samples are balanced in every bucket.
        half_a = [p for p in all_files if _numeric_index(p) < 500]
        half_b = [p for p in all_files if _numeric_index(p) >= 500]
        rng.shuffle(half_a)
        rng.shuffle(half_b)

        n_a = min(len(half_a), per_class // 2)
        n_b = min(len(half_b), per_class - n_a)
        # Interleave halves so every bucket gets ~50% from each hand
        tv_interleaved: List[Path] = []
        for i in range(max(n_a, n_b)):
            if i < n_a:
                tv_interleaved.append(half_a[i])
            if i < n_b:
                tv_interleaved.append(half_b[i])

        for idx, src in enumerate(tv_interleaved):
            bucket_id = (idx % num_buckets) + 1
            subj = f"kaggle_anoshal_{bucket_id:02d}"
            dst_dir = raw_dir / "train_val" / subj / target_cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_path = dst_dir / f"normal_plain__anoshal_{target_cls}_{_numeric_index(src):04d}.jpg"
            with Image.open(src) as img:
                cropped = crop_border(img, border_px=border_px)
                cropped.save(dst_path, format="JPEG", quality=92)
            counts[f"train_val_{target_cls}"] += 1

        if test_per_class > 0:
            rem_a = half_a[n_a:]
            rem_b = half_b[n_b:]
            t_a = min(len(rem_a), test_per_class // 2)
            t_b = min(len(rem_b), test_per_class - t_a)
            test_files = rem_a[:t_a] + rem_b[:t_b]
            dst_dir = raw_dir / "test" / "kaggle_anoshal_test" / target_cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src in test_files:
                dst_path = dst_dir / f"normal_plain__anoshal_test_{target_cls}_{_numeric_index(src):04d}.jpg"
                with Image.open(src) as img:
                    cropped = crop_border(img, border_px=border_px)
                    cropped.save(dst_path, format="JPEG", quality=92)
                counts[f"test_{target_cls}"] += 1

    return counts


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import border-cropped left/right images from Kaggle anoshal dataset."
    )
    parser.add_argument("--rgb-dir", type=Path, default=DEFAULT_ANOSHAL_RGB_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--per-class", type=int, default=800)
    parser.add_argument("--test-per-class", type=int, default=0)
    parser.add_argument("--border-px", type=int, default=8)
    parser.add_argument("--num-buckets", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-swap-lr", action="store_true")
    parser.add_argument("--no-clean", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    counts = import_anoshal_left_right(
        rgb_dir=args.rgb_dir,
        raw_dir=args.raw_dir,
        per_class=args.per_class,
        test_per_class=args.test_per_class,
        border_px=args.border_px,
        num_buckets=args.num_buckets,
        swap_lr=not args.no_swap_lr,
        seed=args.seed,
        clean=not args.no_clean,
    )
    print(
        f"Imported border-cropped ({args.border_px}px removed) anoshal images: "
        f"train_val=(left:{counts['train_val_left']}, right:{counts['train_val_right']}), "
        f"test=(left:{counts['test_left']}, right:{counts['test_right']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
