"""Role 1: Data Engineering & Landmark Feature Pipeline (`data_pipeline/`).

Public interface consumed by teammates:
- Role 2: `data_pipeline/landmarks_raw.npz`, `data_pipeline/landmarks_norm.npz`
- Role 3: `data_pipeline/manifest.csv`, `data_pipeline/images/`
- Role 4: `data_pipeline.extract_landmarks.extract_landmarks`
"""

from data_pipeline.extract_landmarks import (
    LANDMARK_DIM,
    NUM_LANDMARKS,
    HandLandmarkExtractor,
    extract_landmarks,
    normalize_landmarks,
)

__all__ = [
    "NUM_LANDMARKS",
    "LANDMARK_DIM",
    "HandLandmarkExtractor",
    "extract_landmarks",
    "normalize_landmarks",
]
