"""All image processing happens off the Pygame thread. No UI logic here."""

import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Thread
from time import monotonic

from navigation import Observation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUNDLE = HERE / "_bundled"
sys.path[1:1] = [str(ROOT), str(BUNDLE)]
MLP_DIR = ROOT / "models_landmark"
if not (MLP_DIR / "mlp_model.pt").is_file():
    MLP_DIR = BUNDLE / "models_landmark"
CNN_FILE = ROOT / "models_image" / "cnn_model.pt"


@dataclass
class Frame:
    obs: Observation
    image: object = None
    points: tuple = ()


def load_model(name):
    if name == "mlp":
        from models_landmark.inference import LandmarkPredictor

        return LandmarkPredictor.load(MLP_DIR, model="mlp")
    if name == "cnn":
        from models_image.inference import CNNPredictor

        return CNNPredictor()
    raise ValueError("Unknown model: " + name)


def predict(model, name, bgr, norm):
    import numpy as np

    if name == "mlp":
        output = model.predict_proba(norm, hand_detected=True)
    elif hasattr(model, "predict_bgr"):
        output = model.predict_bgr(bgr)
    else:
        from PIL import Image

        output = model.predict_proba(Image.fromarray(bgr[:, :, ::-1].copy()))
    if hasattr(output, "detach"):
        output = output.detach().cpu().numpy()
    p = np.asarray(output, dtype=float).reshape(-1)
    if (
        p.size != 8
        or not np.isfinite(p).all()
        or p.min() < 0
        or p.max() > 1
        or abs(p.sum() - 1) > 0.01
    ):
        raise ValueError("Expected eight probabilities in label order 0-7")
    return int(p.argmax()), float(p.max())


def infer(detector, model, name, bgr):
    raw, norm, hand = detector.extract(bgr)
    if not hand:
        return Frame(Observation(), bgr)
    # Camera frames are never flipped or annotated before classification.
    label, confidence = predict(model, name, bgr, norm)
    pts = tuple((float(x), float(y)) for x, y, _ in raw.reshape(21, 3))
    return Frame(Observation(label, confidence, True), bgr, pts)


def samples():
    import cv2

    return [
        cv2.imread(str(next((BUNDLE / "docs/examples").glob(f"{i}_*.jpg"))))
        for i in range(8)
    ]


class Source(Thread):
    def __init__(self, mode, camera, name):
        super().__init__(daemon=True)
        self.mode, self.camera = mode, camera
        self.request = (0, name, None)
        self.queue = SimpleQueue()
        self.quit = Event()

    def select(self, name, sample=None):
        self.request = (self.request[0] + 1, name, sample)

    def run(self):
        cap = None
        detector = None
        cache = {}
        images = None
        failed = None
        while not self.quit.is_set():
            request = self.request
            generation, name, sample = request
            if generation == failed:
                self.quit.wait(0.05)
                continue
            try:
                stage = "Check vision dependencies"
                import cv2
                from data_pipeline.extract_landmarks import HandLandmarkExtractor

                if detector is None:
                    detector = HandLandmarkExtractor(
                        static_image_mode=self.mode == "samples"
                    )
                stage = f"{name.upper()} load failed · see terminal"
                if name not in cache:
                    cache[name] = load_model(name)
                if self.mode == "samples":
                    stage = "Sample image unavailable"
                    if images is None:
                        images = samples()
                    bgr = images[sample] if sample is not None else images[0] * 0 + 20
                    self.quit.wait(0.11)
                else:
                    stage = "Camera unavailable · R to retry"
                    if cap is None:
                        cap = cv2.VideoCapture(self.camera)
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        cap.release()
                        cap = None
                        raise RuntimeError(
                            "Camera read failed. Check permission or try --camera 1."
                        )
                timestamp = monotonic()
                stage = "Inference failed · see terminal"
                frame = infer(detector, cache[name], name, bgr)
                self.queue.put((request, timestamp, frame))
                # Never accumulate a backlog if the window is being dragged.
                while self.queue.qsize() > 2 and not self.quit.is_set():
                    self.quit.wait(0.005)
            except Exception:  # noqa: BLE001 - fail closed at the worker boundary
                traceback.print_exc()
                failed = generation
                self.queue.put((request, monotonic(), Frame(Observation(error=stage))))
        if cap is not None:
            cap.release()
        if detector is not None:
            detector.close()
