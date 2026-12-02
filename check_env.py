"""Quick environment verification script for all CS 441 teammates.

Usage:
    python check_env.py
    python check_env.py --role 1   # check only Role 1 dependencies
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys
from typing import List, Tuple

ROLE_PACKAGES = {
    1: ["numpy", "pandas", "PIL", "cv2", "mediapipe", "tqdm"],
    2: ["numpy", "pandas", "sklearn", "joblib", "torch", "matplotlib"],
    3: ["numpy", "pandas", "PIL", "torch", "torchvision", "matplotlib"],
    4: ["numpy", "pandas", "sklearn", "matplotlib", "seaborn", "cv2", "mediapipe"],
}


def check_packages(packages: List[str]) -> Tuple[List[str], List[str]]:
    installed: List[str] = []
    missing: List[str] = []
    for pkg in packages:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "installed")
            installed.append(f"{pkg} ({ver})")
        except ImportError:
            missing.append(pkg)
    return installed, missing


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify Python version and installed packages for this project."
    )
    parser.add_argument(
        "--role",
        type=int,
        choices=(1, 2, 3, 4),
        default=None,
        help="Optional role number (1-4) to check role-specific packages only.",
    )
    args = parser.parse_args()

    py_ver = sys.version_info
    print(f"Python: {py_ver.major}.{py_ver.minor}.{py_ver.micro} ({sys.executable})")
    if py_ver < (3, 9) or py_ver >= (3, 13):
        print(
            "  [WARNING] Python 3.10 or 3.11 is recommended for MediaPipe & PyTorch compatibility."
        )

    if args.role is not None:
        pkgs = ROLE_PACKAGES[args.role]
        print(f"\nChecking packages for Role {args.role}:")
    else:
        seen = set()
        pkgs = []
        for role_list in ROLE_PACKAGES.values():
            for p in role_list:
                if p not in seen:
                    seen.add(p)
                    pkgs.append(p)
        print("\nChecking all project packages:")

    installed, missing = check_packages(pkgs)
    for item in installed:
        print(f"  [OK]      {item}")
    for item in missing:
        print(f"  [MISSING] {item}")

    # Verify config/labels.json and data_pipeline importability
    repo_root = Path(__file__).resolve().parent
    labels_ok = (repo_root / "config" / "labels.json").exists()
    print(f"\nconfig/labels.json: {'[OK]' if labels_ok else '[MISSING]'}")

    try:
        from data_pipeline.extract_landmarks import LANDMARK_DIM, normalize_landmarks
        import numpy as np

        _ = normalize_landmarks(np.zeros(LANDMARK_DIM, dtype=np.float32))
        print("data_pipeline.extract_landmarks: [OK]")
    except Exception as exc:
        print(f"data_pipeline.extract_landmarks: [ERROR] {exc}")
        return 1

    if missing:
        req_file = "data_pipeline/requirements.txt" if args.role == 1 else "requirements.txt"
        print(f"\nSome packages are missing. Install them with:\n  pip install -r {req_file}")
        return 1

    print("\nEnvironment check PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
