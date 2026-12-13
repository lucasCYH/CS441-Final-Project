"""Manifest validation and orientation-safe image preprocessing"""
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps, ImageDraw, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def suppress_background(image, raw, detected, style='hull'):
    """Keep a padded hull or palm/finger mask, estimated from hand landmarks."""
    if not detected:
        return image
    import cv2
    points = np.asarray(raw, dtype=np.float32).reshape(21,3)[:,:2]
    if not np.isfinite(points).all():
        raise ValueError('Hand landmarks must be finite')
    points = points * [image.width,image.height]
    span = float(np.ptp(points,axis=0).max())
    if span < 2:
        return image
    if style not in ['hull','anatomical']:
        raise ValueError('Unknown hand mask style')
    palm = points[[0,1,2,5,9,13,17]] if style == 'anatomical' else points
    hull = cv2.convexHull(np.rint(palm).astype(np.int32)).reshape(-1,2)
    vertices = [tuple(map(int,p)) for p in hull]
    radius = max(2,round(span*.12)) if style == 'hull' else max(2,round(span*.095))
    mask = Image.new('L',image.size,0)
    draw = ImageDraw.Draw(mask)
    draw.polygon(vertices,fill=255)
    draw.line(vertices+vertices[:1],fill=255,width=2*radius)
    for x,y in vertices:
        draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill=255)
    if style == 'anatomical':
        finger_radius = max(2,round(float(np.clip(np.linalg.norm(points[5]-points[17])*.16,span*.045,span*.085))))
        for chain in [[1,2,3,4],[5,6,7,8],[9,10,11,12],[13,14,15,16],[17,18,19,20]]:
            joints = [tuple(map(int,np.rint(points[k]))) for k in chain]
            draw.line(joints,fill=255,width=2*finger_radius)
            for x,y in joints:
                draw.ellipse((x-finger_radius,y-finger_radius,x+finger_radius,y+finger_radius),fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(max(.5,radius*.12)))
    return Image.composite(image,Image.new('RGB',image.size,(124,116,104)),mask)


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


def image_transform(size=224, training=False, appearance=False, neutral_background=False):
    # Callers first pad to a square, preserving aspect ratio and fingertips.
    operations = [transforms.Resize(size), transforms.CenterCrop(size)]
    if training:
        operations += [
            transforms.RandomAffine(degrees=10, translate=(0.04, 0.04), scale=(0.9, 1.05),
                                    fill=(124,116,104) if neutral_background else 0),
        ]
        if not neutral_background:
            operations.append(transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.1))
        if appearance and not neutral_background:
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
                 paired_views=False, appearance=False, dual_views=False, background_suppression=False,
                 hand_mask_style='hull', context_assets=None, manifest_path=ROOT/'data_pipeline/manifest.csv',
                 context_rotation=0, context_aspect_jitter=0):
        if background_suppression and not dual_views:
            raise ValueError('Background suppression requires dual views')
        if context_assets and not (training and dual_views and background_suppression):
            raise ValueError('Hand-context augmentation requires masked dual-view training')
        if dual_views and (paired_views or composite_assets or finger_supervision or hand_crop):
            raise ValueError('Dual views use original/full and hand crops only')
        if paired_views and (not training or composite_assets is None or hand_crop or finger_supervision):
            raise ValueError('Paired views require training, composite assets, and no hand-crop/finger auxiliary mode')
        self.frame = frame.reset_index(drop=True)
        self.root = Path(root)
        self.transform = image_transform(size, training, appearance, background_suppression)
        self.appearance = appearance
        self.paired_views = paired_views
        self.dual_views = dual_views
        self.background_suppression = background_suppression
        self.hand_mask_style = hand_mask_style
        self.size = size
        self.training = training
        self.composite_evaluation = composite_evaluation
        self.composer = None
        self.context_augmenter = None
        if context_assets:
            from .context_augmentation import HandContextAugmenter
            self.context_augmenter = HandContextAugmenter(context_assets, manifest_path, context_rotation,
                                                         context_aspect_jitter)
        self.landmark_lookup = None
        self.hand_crop = hand_crop
        self.finger_supervision = finger_supervision
        if finger_supervision or hand_crop or dual_views:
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
        if self.dual_views:
            raw, detected = self.landmark_lookup[str(row.image_id)]
            label = int(row.label_id)
            if self.context_augmenter is not None:
                image, raw, label = self.context_augmenter(image, raw, detected, row.image_id, label)
            if self.background_suppression:
                if self.training:
                    image = transforms.ColorJitter(brightness=.25,contrast=.25,saturation=.1)(image)
                    if self.appearance:
                        from .augmentation import appearance_augment
                        image = appearance_augment(image)
                image = suppress_background(image, raw, detected, self.hand_mask_style)
            local = crop_hand(image, raw, detected, self.training)
            tensors = [self.transform(ImageOps.pad(view, (self.size,self.size), color=(124,116,104)))
                       for view in (image,local)]
            return torch.stack(tensors), label, str(row.image_id)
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
