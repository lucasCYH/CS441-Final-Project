"""Load once, then call predictor.predict_proba(PIL_image_or_path)"""
from pathlib import Path
from time import perf_counter
import torch
from PIL import ImageOps

from .data import image_transform, load_image
from .model import build_model, choose_device, synchronize


class CNNPredictor:
    def __init__(self, checkpoint=Path(__file__).with_name('cnn_model.pt'), device='auto'):
        self.device = choose_device(device)
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.model = build_model()
        self.model.load_state_dict(saved['state_dict'])
        self.model.to(self.device).eval()
        self.size = saved['image_size']
        self.transform = image_transform(self.size)
        self.labels = saved['labels']

    def predict_timed(self, image):
        # Includes image loading/preprocessing and transfer; excludes model construction.
        synchronize(self.device)
        start = perf_counter()
        image = ImageOps.pad(load_image(image), (self.size, self.size), color=(124, 116, 104))
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probabilities = self.model(tensor).softmax(dim=1)[0].cpu().numpy()
        synchronize(self.device)
        return probabilities, (perf_counter() - start) * 1000

    def predict_proba(self, image):
        return self.predict_timed(image)[0]


_default_predictor = None


def predict_proba(image):
    global _default_predictor
    if _default_predictor is None:
        _default_predictor = CNNPredictor()
    return _default_predictor.predict_proba(image)
