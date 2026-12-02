"""Hand landmark extraction and orientation-preserving normalization.

Exposes the contract required by Team_Division.md:
    extract_landmarks(image) -> (raw_vec, norm_vec, hand_detected)

Design notes:
- Extracts 21 3D hand landmarks (x, y, z) -> 63-dimensional float32 vector.
- Normalization performs ONLY:
    1. Position normalization (translate wrist landmark #0 to the origin).
    2. Scale normalization (divide by max Euclidean distance from wrist).
  Rotation is intentionally NOT normalized because directional gestures
  (`forward`, `left`, `right`, `speed_up`, `slow_down`) depend on orientation.
- When no hand is detected, returns zero vectors of shape (63,) and False.
- Supports both MediaPipe legacy `mp.solutions.hands` and the newer
  `mp.tasks.vision.HandLandmarker` API (requires `hand_landmarker.task` model).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union
import urllib.request

import numpy as np
from PIL import Image

NUM_LANDMARKS = 21
LANDMARK_COORDS = 3
LANDMARK_DIM = NUM_LANDMARKS * LANDMARK_COORDS  # 63
WRIST_INDEX = 0

HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "assets" / "hand_landmarker.task"

ImageInput = Union[np.ndarray, Image.Image, str, Path]


def normalize_landmarks(raw_vec: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalize a 63-D hand landmark vector for position and scale only.

    Orientation is strictly preserved (no rotation alignment).

    Args:
        raw_vec: Array of shape (63,) or (21, 3) containing raw (x, y, z)
            hand landmark coordinates.
        eps: Small constant to prevent division by zero.

    Returns:
        Normalized float32 array of shape (63,). Returns a zero vector if the
        input is all zeros (no hand detected).
    """
    arr = np.asarray(raw_vec, dtype=np.float32)
    if arr.shape == (LANDMARK_DIM,):
        pts = arr.reshape(NUM_LANDMARKS, LANDMARK_COORDS).copy()
    elif arr.shape == (NUM_LANDMARKS, LANDMARK_COORDS):
        pts = arr.copy()
    else:
        raise ValueError(
            f"Expected raw_vec shape ({LANDMARK_DIM},) or "
            f"({NUM_LANDMARKS}, {LANDMARK_COORDS}), got {arr.shape}"
        )

    if not np.any(pts):
        return np.zeros(LANDMARK_DIM, dtype=np.float32)

    # 1. Position normalization: translate wrist (landmark 0) to origin.
    pts -= pts[WRIST_INDEX]

    # 2. Scale normalization: divide by max Euclidean distance from wrist.
    #    Using 3D norm keeps coordinates bounded in [-1, 1] and avoids blow-up
    #    under foreshortening while preserving 3D hand orientation.
    distances = np.linalg.norm(pts, axis=1)
    scale = float(np.max(distances))
    if scale < eps:
        return np.zeros(LANDMARK_DIM, dtype=np.float32)

    pts /= scale
    return pts.reshape(LANDMARK_DIM).astype(np.float32)


def _to_rgb_uint8(image: ImageInput, color_format: str = "bgr") -> np.ndarray:
    """Convert an image path, PIL Image, or numpy array to an RGB uint8 array."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as pil_img:
            return np.asarray(pil_img.convert("RGB"), dtype=np.uint8)

    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)

    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            # Grayscale -> RGB
            rgb = np.stack([image, image, image], axis=-1)
        elif image.ndim == 3 and image.shape[2] == 4:
            if color_format.lower() == "bgr":
                rgb = image[:, :, [2, 1, 0]]
            else:
                rgb = image[:, :, :3]
        elif image.ndim == 3 and image.shape[2] == 3:
            if color_format.lower() == "bgr":
                rgb = image[:, :, ::-1]
            elif color_format.lower() == "rgb":
                rgb = image
            else:
                raise ValueError(f"Unsupported color_format: {color_format!r}")
        else:
            raise ValueError(f"Expected HxWx3/4 or HxW image array, got {image.shape}")

        return np.ascontiguousarray(rgb, dtype=np.uint8)

    raise TypeError(
        f"Unsupported image type {type(image).__name__}; expected np.ndarray, "
        "PIL.Image.Image, str, or Path."
    )


def _ensure_landmarker_model(model_path: Path) -> Path:
    """Ensure the MediaPipe HandLandmarker `.task` model file exists locally."""
    if model_path.exists():
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(HAND_LANDMARKER_MODEL_URL, model_path)
    except Exception as exc:
        raise RuntimeError(
            f"MediaPipe Tasks API requires the hand_landmarker.task model at "
            f"{model_path}. Automatic download failed ({exc}). Please download it "
            f"manually from:\n  {HAND_LANDMARKER_MODEL_URL}"
        ) from exc
    return model_path


class HandLandmarkExtractor:
    """MediaPipe-backed hand landmark extractor with clean lifecycle management."""

    def __init__(
        self,
        static_image_mode: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_path: Optional[Union[str, Path]] = None,
    ) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise ImportError(
                "mediapipe is not installed. Install dependencies with:\n"
                "  pip install -r data_pipeline/requirements.txt"
            ) from exc

        self._mp = mp
        self._backend: str
        self._detector = None

        # Prefer legacy mp.solutions.hands when available (no external .task download needed)
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._backend = "solutions"
            self._detector = mp.solutions.hands.Hands(
                static_image_mode=static_image_mode,
                max_num_hands=1,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        elif hasattr(mp, "tasks") and hasattr(mp.tasks, "vision"):
            self._backend = "tasks"
            resolved_model = _ensure_landmarker_model(
                Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
            )
            base_options = mp.tasks.BaseOptions(model_asset_path=str(resolved_model))
            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
        else:
            raise RuntimeError(
                "Unsupported mediapipe installation: neither `mp.solutions.hands` "
                "nor `mp.tasks.vision.HandLandmarker` was found."
            )

    def extract(
        self, image: ImageInput, color_format: str = "bgr"
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Extract raw and normalized 63-D landmarks from a single image.

        Args:
            image: OpenCV BGR array (default), RGB array (with color_format="rgb"),
                PIL.Image, or file path.
            color_format: Channel order when `image` is a numpy array ("bgr" or "rgb").

        Returns:
            (raw_vec, norm_vec, hand_detected)
        """
        rgb = _to_rgb_uint8(image, color_format=color_format)
        landmarks = None

        if self._backend == "solutions":
            result = self._detector.process(rgb)
            if result.multi_hand_landmarks:
                landmarks = result.multi_hand_landmarks[0].landmark
        else:
            mp_image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB, data=rgb
            )
            result = self._detector.detect(mp_image)
            if result.hand_landmarks:
                landmarks = result.hand_landmarks[0]

        if not landmarks:
            zeros = np.zeros(LANDMARK_DIM, dtype=np.float32)
            return zeros, zeros.copy(), False

        coords = np.array(
            [[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32
        )
        raw_vec = coords.reshape(LANDMARK_DIM)
        norm_vec = normalize_landmarks(raw_vec)
        return raw_vec, norm_vec, True

    def close(self) -> None:
        if self._detector is not None and hasattr(self._detector, "close"):
            self._detector.close()
            self._detector = None

    def __enter__(self) -> "HandLandmarkExtractor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


_DEFAULT_EXTRACTOR: Optional[HandLandmarkExtractor] = None


def extract_landmarks(
    image: ImageInput, color_format: str = "bgr"
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Module-level convenience API matching Team_Division.md.

    Args:
        image: Input image (OpenCV BGR numpy array by default, PIL Image, or path).
        color_format: "bgr" (default, OpenCV convention) or "rgb" for numpy arrays.

    Returns:
        Tuple of `(raw_vec, norm_vec, hand_detected)` where:
            - `raw_vec`: np.ndarray of shape (63,), float32
            - `norm_vec`: np.ndarray of shape (63,), float32
            - `hand_detected`: bool
    """
    global _DEFAULT_EXTRACTOR
    if _DEFAULT_EXTRACTOR is None:
        _DEFAULT_EXTRACTOR = HandLandmarkExtractor(static_image_mode=True)
    return _DEFAULT_EXTRACTOR.extract(image, color_format=color_format)
