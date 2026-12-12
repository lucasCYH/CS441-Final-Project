"""Load once, then call predictor.predict_proba(PIL_image_or_path)"""
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from PIL import Image, ImageOps

from .data import image_transform, load_image, crop_hand, suppress_background
from .model import build_model, choose_device, synchronize


class CNNPredictor:
    def __init__(self, checkpoint=Path(__file__).with_name('cnn_model.pt'), device='auto'):
        self.device = choose_device(device)
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.architecture = saved.get('architecture', 'mobilenet_v2')
        self.model = build_model(architecture=self.architecture)
        self.model.load_state_dict(saved['state_dict'])
        self.model.to(self.device).eval()
        self.size = saved['image_size']
        self.transform = image_transform(self.size)
        self.labels = saved['labels']
        self.hand_crop = saved.get('config', {}).get('hand_crop', False)
        self.dual_views = bool(getattr(self.model, 'expects_dual', False))
        self.background_suppression = saved.get('config',{}).get('background_suppression',False)
        self.hand_mask_style = saved.get('config',{}).get('hand_mask_style','hull')
        self.extractor = None
        self.capture_input = False
        self.input_preview = None

    def predict_timed(self, image, *, raw_landmarks=None, hand_detected=None):
        # Includes image loading/preprocessing and transfer; excludes model construction.
        synchronize(self.device)
        start = perf_counter()
        image = load_image(image)
        full_image = image
        if self.hand_crop or self.dual_views:
            if raw_landmarks is None:
                if self.extractor is None:
                    from data_pipeline.extract_landmarks import HandLandmarkExtractor
                    self.extractor = HandLandmarkExtractor(static_image_mode=True)
                raw_landmarks, _, hand_detected = self.extractor.extract(image)
            elif hand_detected is None:
                raise ValueError('Provide hand_detected with raw_landmarks')
            if self.background_suppression:
                image = suppress_background(image,raw_landmarks,hand_detected,self.hand_mask_style)
                full_image = image
            image = crop_hand(image, raw_landmarks, hand_detected)
        image = ImageOps.pad(image, (self.size, self.size), color=(124, 116, 104))
        if self.dual_views:
            full_image = ImageOps.pad(full_image,(self.size,self.size),color=(124,116,104))
            tensor = torch.stack([self.transform(full_image),self.transform(image)]).unsqueeze(0).to(self.device)
        else:
            tensor = self.transform(image).unsqueeze(0).to(self.device)
        if self.capture_input:
            if self.dual_views:
                self.input_preview = Image.new('RGB',(2*self.size,self.size))
                self.input_preview.paste(full_image,(0,0))
                self.input_preview.paste(image,(self.size,0))
            else:
                self.input_preview = image.copy()
        with torch.inference_mode():
            probabilities = self.model(tensor).softmax(dim=1)[0].cpu().numpy()
        synchronize(self.device)
        return probabilities, (perf_counter() - start) * 1000

    def predict_proba(self, image):
        return self.predict_timed(image)[0]

    def predict_bgr(self, frame, *, raw_landmarks=None, hand_detected=None):
        """Predict a native, unmirrored OpenCV frame; flip only its display preview."""
        if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3
                or not frame.shape[0] or not frame.shape[1] or frame.dtype != np.uint8):
            raise ValueError('Expected a non-empty uint8 OpenCV BGR frame of shape (H, W, 3)')
        return self.predict_timed(Image.fromarray(frame[:, :, ::-1].copy()),
                                  raw_landmarks=raw_landmarks, hand_detected=hand_detected)[0]

    def close(self):
        if self.extractor is not None:
            self.extractor.close()
            self.extractor = None


_default_predictor = None


def predict_proba(image):
    global _default_predictor
    if _default_predictor is None:
        _default_predictor = CNNPredictor()
    return _default_predictor.predict_proba(image)
