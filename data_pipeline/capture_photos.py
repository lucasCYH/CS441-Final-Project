"""Lightweight webcam static-photo capture helper (no video recording).

Saves single JPEG photos straight into the raw folder structure expected by
`data_pipeline/build_manifest.py`:
    data_pipeline/raw/<pool>/<subject_id>/<label_name>/<lighting>_<background>__<timestamp>.jpg

Controls while the window is focused:
    0 - 7 : Select gesture class from config/labels.json
    SPACE : Capture one static photo
    l     : Cycle lighting tag (bright -> normal -> dim)
    b     : Cycle background tag (plain -> cluttered)
    q/ESC : Quit
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

from data_pipeline.build_manifest import (
    DEFAULT_LABELS_PATH,
    DEFAULT_RAW_DIR,
    VALID_BACKGROUND,
    VALID_LIGHTING,
    load_label_map,
)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture static hand-gesture photos via webcam into raw dataset folders."
    )
    parser.add_argument(
        "--pool",
        choices=("train_val", "test"),
        default="test",
        help="Target split pool (use 'test' for unseen test subjects).",
    )
    parser.add_argument(
        "--subject",
        required=True,
        help="Subject identifier (e.g., member_01, friend_02, or none for empty bg).",
    )
    parser.add_argument(
        "--lighting",
        choices=VALID_LIGHTING,
        default="normal",
    )
    parser.add_argument(
        "--background",
        choices=VALID_BACKGROUND,
        default="plain",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit(
            "opencv-python is required for webcam capture. Install with:\n"
            "  pip install -r data_pipeline/requirements.txt"
        ) from exc

    label_map = load_label_map(DEFAULT_LABELS_PATH)
    current_label = 0
    lighting_idx = VALID_LIGHTING.index(args.lighting)
    bg_idx = VALID_BACKGROUND.index(args.background)
    counts = {lid: 0 for lid in label_map}

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open webcam index {args.camera}.")

    print("Controls: [0-7] class | [SPACE] snap photo | [l] lighting | [b] background | [q] quit")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            lighting = VALID_LIGHTING[lighting_idx]
            background = VALID_BACKGROUND[bg_idx]
            label_name = label_map[current_label]

            display = frame.copy()
            hud_lines = [
                f"Pool: {args.pool} | Subject: {args.subject}",
                f"Class [{current_label}]: {label_name} (saved: {counts[current_label]})",
                f"Lighting(l): {lighting} | Background(b): {background}",
                "SPACE=Capture | 0-7=Class | q=Quit",
            ]
            for i, text in enumerate(hud_lines):
                cv2.putText(
                    display,
                    text,
                    (12, 28 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow("CS441 Static Photo Capture", display)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            if ord("0") <= key <= ord("7"):
                current_label = key - ord("0")
            elif key == ord("l"):
                lighting_idx = (lighting_idx + 1) % len(VALID_LIGHTING)
            elif key == ord("b"):
                bg_idx = (bg_idx + 1) % len(VALID_BACKGROUND)
            elif key == ord(" "):
                out_dir = args.raw_dir / args.pool / args.subject / label_name
                out_dir.mkdir(parents=True, exist_ok=True)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                fname = f"{lighting}_{background}__{ts}.jpg"
                out_path = out_dir / fname
                cv2.imwrite(str(out_path), frame)
                counts[current_label] += 1
                print(f"Saved [{current_label}:{label_name}] -> {out_path}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("Session capture counts:", counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
