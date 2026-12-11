"""Manifest validation and orientation-safe image preprocessing"""
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def crop_hand(image, raw, detected, training=False):
    """Use a padded, unrotated hand box consistently for training and inference."""
    if not detected:
        return image
    points = np.asarray(raw, dtype=np.float32).reshape(21, 3)[:, :2]
    if not np.isfinite(points).all():
        raise ValueError('Hand landmarks must be finite')
    points = points * [image.width, image.height]
    low, high = points.min(0), points.max(0)
    span = float(max(high - low))
    if span < 2:
        return image
    center = (low + high) / 2
    margin = random.uniform(1.35, 1.9) if training else 1.6
    if training:
        center += np.array([random.uniform(-.05, .05), random.uniform(-.05, .05)]) * span
    half = span * margin / 2
    left, top = np.maximum(0, np.floor(center - half)).astype(int)
    right, bottom = np.minimum([image.width, image.height], np.ceil(center + half)).astype(int)
    if right <= left or bottom <= top:
        return image
    return image.crop((left, top, right, bottom))


def finger_extensions(raw, image_size):
    """Rotation/scale-invariant training targets: fingertip distance / chain length."""
    width, height = image_size
    points = np.asarray(raw, dtype=np.float32).reshape(21, 3) * [width, height, width]
    targets = []
    for chain in [(1,2,3,4), (5,6,7,8), (9,10,11,12), (13,14,15,16), (17,18,19,20)]:
        finger = points[list(chain)]
        length = np.linalg.norm(np.diff(finger, axis=0), axis=1).sum()
        targets.append(np.linalg.norm(finger[-1] - finger[0]) / max(length, 1e-6))
    return np.clip(targets, 0, 1).astype(np.float32)


def read_manifest(path, root=ROOT):
    frame = pd.read_csv(path, keep_default_na=False)
    required = {'image_id', 'filepath', 'label_id', 'split', 'subject_id', 'lighting', 'background'}
    if not required.issubset(frame.columns):
        raise ValueError(f'Missing manifest columns: {required - set(frame.columns)}')
    if frame.empty or frame.image_id.duplicated().any():
        raise ValueError('Manifest must be nonempty with unique image IDs')
    if not frame.label_id.isin(range(8)).all() or not frame.split.isin(['train', 'val', 'test']).all():
        raise ValueError('Invalid labels or splits')
    if any(not (frame.split == split).any() for split in ('train', 'val', 'test')):
        raise ValueError('All three splits are required')
    subjects = frame[frame.subject_id != 'none']
    test_subjects = set(subjects.loc[subjects.split == 'test', 'subject_id'])
    if test_subjects & set(subjects.loc[subjects.split != 'test', 'subject_id']):
        raise ValueError('Test subjects overlap training/validation subjects')
    missing = [p for p in frame.filepath if not (Path(root) / p).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} images missing; first: {missing[0]}. Download images_v1.zip from release data-v1 and unzip at repository root.')
    return frame


def image_transform(size=224, training=False, appearance=False):
    # Callers first pad to a square, preserving aspect ratio and fingertips.
    operations = [transforms.Resize(size), transforms.CenterCrop(size)]
    if training:
        operations += [
            transforms.RandomAffine(degrees=10, translate=(0.04, 0.04), scale=(0.9, 1.05)),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.1),
        ]
        if appearance:
            from .augmentation import appearance_augment
            operations.append(appearance_augment)
    operations += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    if training:
        operations += [transforms.RandomErasing(p=0.15, scale=(0.01, 0.06), ratio=(0.5, 2.0))]
    return transforms.Compose(operations)


def load_image(image):
    if isinstance(image, (str, Path)):
        with Image.open(image) as source:
            return ImageOps.exif_transpose(source).convert('RGB')
    if not isinstance(image, Image.Image):
        raise TypeError('Expected a PIL RGB image or image path; convert OpenCV BGR frames to RGB first')
    return ImageOps.exif_transpose(image).convert('RGB')


class GestureDataset(Dataset):
    def __init__(self, frame, root=ROOT, size=224, training=False, composite_assets=None, composite_evaluation=False,
                 finger_supervision=False, landmarks_path=ROOT/'data_pipeline/landmarks_raw.npz', hand_crop=False,
                 paired_views=False, appearance=False):
        if paired_views and (not training or composite_assets is None or hand_crop or finger_supervision):
            raise ValueError('Paired views require training, composite assets, and no hand-crop/finger auxiliary mode')
        self.frame = frame.reset_index(drop=True)
        self.root = Path(root)
        self.transform = image_transform(size, training, appearance)
        self.paired_views = paired_views
        self.size = size
        self.training = training
        self.composite_evaluation = composite_evaluation
        self.composer = None
        self.landmark_lookup = None
        self.hand_crop = hand_crop
        self.finger_supervision = finger_supervision
        if finger_supervision or hand_crop:
            split = str(self.frame.iloc[0]['split'])
            with np.load(landmarks_path) as features:
                self.landmark_lookup = {str(i):(x, bool(h)) for i,x,h in zip(features['id_'+split], features['X_'+split], features['hand_'+split])}
        if composite_assets is not None and (training or composite_evaluation):
            from .augmentation import BackgroundComposer
            # Keep the validation render fixed across model input resolutions.
            self.composer = BackgroundComposer(composite_assets, str(self.frame.iloc[0]['split']), 320 if composite_evaluation else size)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        image = load_image(self.root / row.filepath)
        if self.paired_views:
            changed = self.composer.compose(row.image_id, image, random)
            views = [self.transform(ImageOps.pad(view, (self.size, self.size), color=(124, 116, 104)))
                     for view in (image, changed)]
            return torch.stack(views), int(row.label_id), str(row.image_id)
        if self.landmark_lookup is not None:
            raw, detected = self.landmark_lookup[str(row.image_id)]
            if self.finger_supervision:
                extension = finger_extensions(raw, image.size) if detected else np.zeros(5, dtype=np.float32)
        if self.hand_crop:
            image = crop_hand(image, raw, detected, self.training)
        if self.composer is not None:
            rng = random.Random(f'validation:{row.image_id}') if self.composite_evaluation else random
            if self.composite_evaluation or rng.random() < .7:
                image = self.composer.compose(row.image_id, image, rng)
        image = ImageOps.pad(image, (self.size, self.size), color=(124, 116, 104))
        item = self.transform(image), int(row.label_id), str(row.image_id)
        return (*item, extension, detected) if self.finger_supervision else item
