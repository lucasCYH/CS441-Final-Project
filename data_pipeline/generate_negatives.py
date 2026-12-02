"""Zero-video negative sample generator for class 7 (`no_or_other_gesture`).

Provides two programmatic generators so Role 1 never needs to record videos:
1. `crop-bg`: Crops empty background patches from images that come with hand
   bounding-box annotations (e.g., HaGRID JSON format), guaranteeing no overlap
   with any hand box.
2. `corrupt-hands`: Generates partial / cropped / motion-blurred / occluded
   negative samples from existing non-command gesture images (e.g., peace/OK/rock),
   preserving `subject_id` so subject-disjoint splits remain intact.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _boxes_overlap(
    a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]
) -> bool:
    """Return True if two (x1, y1, x2, y2) boxes overlap."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1)


def crop_background_patch(
    image: Image.Image,
    normalized_bboxes: Sequence[Sequence[float]],
    rng: random.Random,
    min_scale: float = 0.25,
    max_scale: float = 0.5,
    max_attempts: int = 30,
) -> Optional[Image.Image]:
    """Crop a background patch that does not intersect any hand bounding box.

    Args:
        image: Source PIL image.
        normalized_bboxes: Sequence of `[x, y, w, h]` in normalized [0, 1] coords
            (standard HaGRID annotation format).
        rng: Random generator.
        min_scale: Minimum crop width/height fraction.
        max_scale: Maximum crop width/height fraction.
        max_attempts: Maximum random trials before giving up.

    Returns:
        Cropped RGB PIL image, or None if no clean background patch was found.
    """
    width, height = image.size
    hand_boxes: List[Tuple[float, float, float, float]] = []
    for bbox in normalized_bboxes:
        if len(bbox) != 4:
            continue
        x, y, w, h = bbox
        # Pad hand box slightly by 5% to avoid stray fingertips at the crop edge.
        pad_x = 0.05 * w
        pad_y = 0.05 * h
        hand_boxes.append(
            (
                max(0.0, (x - pad_x) * width),
                max(0.0, (y - pad_y) * height),
                min(float(width), (x + w + pad_x) * width),
                min(float(height), (y + h + pad_y) * height),
            )
        )

    for _ in range(max_attempts):
        cw = int(width * rng.uniform(min_scale, max_scale))
        ch = int(height * rng.uniform(min_scale, max_scale))
        if cw < 80 or ch < 80 or cw >= width or ch >= height:
            continue
        x1 = rng.randint(0, width - cw)
        y1 = rng.randint(0, height - ch)
        candidate = (float(x1), float(y1), float(x1 + cw), float(y1 + ch))
        if all(not _boxes_overlap(candidate, hb) for hb in hand_boxes):
            return image.crop((x1, y1, x1 + cw, y1 + ch)).convert("RGB")
    return None


def make_partial_crop(image: Image.Image, rng: random.Random) -> Image.Image:
    """Crop an edge region so any hand in the image is only partially visible."""
    w, h = image.size
    crop_w = int(w * rng.uniform(0.45, 0.65))
    crop_h = int(h * rng.uniform(0.45, 0.65))
    corner = rng.choice(["top_left", "top_right", "bottom_left", "bottom_right"])
    if corner == "top_left":
        box = (0, 0, crop_w, crop_h)
    elif corner == "top_right":
        box = (w - crop_w, 0, w, crop_h)
    elif corner == "bottom_left":
        box = (0, h - crop_h, crop_w, h)
    else:
        box = (w - crop_w, h - crop_h, w, h)
    return image.crop(box).convert("RGB")


def make_motion_blur(image: Image.Image, rng: random.Random) -> Image.Image:
    """Apply directional blur to simulate fast transitional hand motion."""
    radius = rng.uniform(3.0, 6.5)
    return image.convert("RGB").filter(ImageFilter.GaussianBlur(radius=radius))


def make_occluded_hand(image: Image.Image, rng: random.Random) -> Image.Image:
    """Add a solid occluding rectangle covering 30%-45% of the frame."""
    img = image.convert("RGB").copy()
    w, h = img.size
    occ_w = int(w * rng.uniform(0.35, 0.55))
    occ_h = int(h * rng.uniform(0.35, 0.55))
    x1 = rng.randint(0, max(0, w - occ_w))
    y1 = rng.randint(0, max(0, h - occ_h))
    fill = tuple(rng.randint(20, 220) for _ in range(3))
    draw = ImageDraw.Draw(img)
    draw.rectangle([x1, y1, x1 + occ_w, y1 + occ_h], fill=fill)
    return img


def generate_corrupted_negatives(
    input_dir: Path,
    output_dir: Path,
    max_images: int = 300,
    seed: int = 42,
) -> int:
    """Generate partial/blurred/occluded negative images from non-command sources.

    Preserves `<subject_id>` folder structure if present under `input_dir`,
    or writes directly into `output_dir` for flat input folders.
    """
    rng = random.Random(seed)
    sources = sorted(
        p
        for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not sources:
        return 0

    rng.shuffle(sources)
    selected = sources[:max_images]
    transforms = [
        ("partial", make_partial_crop),
        ("blur", make_motion_blur),
        ("occluded", make_occluded_hand),
    ]

    created = 0
    for idx, src in enumerate(selected):
        tag, fn = transforms[idx % len(transforms)]
        rel_parent = src.parent.relative_to(input_dir)
        dst_dir = output_dir / rel_parent
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_path = dst_dir / f"{src.stem}__{tag}.jpg"
        with Image.open(src) as img:
            out = fn(img, rng)
            out.save(dst_path, format="JPEG", quality=90)
        created += 1
    return created


def generate_background_crops_from_hagrid(
    annotations_json: Path,
    images_dir: Path,
    output_dir: Path,
    max_crops: int = 300,
    seed: int = 42,
) -> int:
    """Crop empty background negatives from a HaGRID annotation JSON + image folder."""
    rng = random.Random(seed)
    with open(annotations_json, "r", encoding="utf-8") as f:
        annotations = json.load(f)

    items = list(annotations.items())
    rng.shuffle(items)
    output_dir.mkdir(parents=True, exist_ok=True)

    created = 0
    for img_id, meta in items:
        if created >= max_crops:
            break
        bboxes = meta.get("bboxes", [])
        img_path = None
        for ext in (".jpg", ".jpeg", ".png"):
            candidate = images_dir / f"{img_id}{ext}"
            if candidate.exists():
                img_path = candidate
                break
        if img_path is None:
            continue

        with Image.open(img_path) as img:
            patch = crop_background_patch(img, bboxes, rng=rng)
            if patch is None:
                continue
            dst_path = output_dir / f"bg_{created + 1:05d}.jpg"
            patch.save(dst_path, format="JPEG", quality=90)
            created += 1

    return created


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate class-7 negative samples without recording videos."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bg = sub.add_parser(
        "crop-bg",
        help="Crop empty background patches from HaGRID images using hand bboxes.",
    )
    p_bg.add_argument("--annotations", type=Path, required=True)
    p_bg.add_argument("--images-dir", type=Path, required=True)
    p_bg.add_argument("--output-dir", type=Path, required=True)
    p_bg.add_argument("--max-crops", type=int, default=300)
    p_bg.add_argument("--seed", type=int, default=42)

    p_corrupt = sub.add_parser(
        "corrupt-hands",
        help="Generate partial/blurred/occluded hands from non-command gesture images.",
    )
    p_corrupt.add_argument("--input-dir", type=Path, required=True)
    p_corrupt.add_argument("--output-dir", type=Path, required=True)
    p_corrupt.add_argument("--max-images", type=int, default=300)
    p_corrupt.add_argument("--seed", type=int, default=42)

    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.command == "crop-bg":
        n = generate_background_crops_from_hagrid(
            annotations_json=args.annotations,
            images_dir=args.images_dir,
            output_dir=args.output_dir,
            max_crops=args.max_crops,
            seed=args.seed,
        )
        print(f"Created {n} background crop images in {args.output_dir}")
        return 0

    if args.command == "corrupt-hands":
        n = generate_corrupted_negatives(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            max_images=args.max_images,
            seed=args.seed,
        )
        print(f"Created {n} partial/blurred/occluded images in {args.output_dir}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
