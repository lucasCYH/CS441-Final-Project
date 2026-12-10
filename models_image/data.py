"""Manifest validation and orientation-safe image preprocessing"""
from pathlib import Path
import pandas as pd
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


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


def image_transform(size=224, training=False):
    # Callers first pad to a square, preserving aspect ratio and fingertips.
    operations = [transforms.Resize(size), transforms.CenterCrop(size)]
    if training:
        operations += [
            transforms.RandomAffine(degrees=10, translate=(0.04, 0.04), scale=(0.9, 1.05)),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.1),
        ]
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
    def __init__(self, frame, root=ROOT, size=224, training=False):
        self.frame = frame.reset_index(drop=True)
        self.root = Path(root)
        self.transform = image_transform(size, training)
        self.size = size

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        image = load_image(self.root / row.filepath)
        image = ImageOps.pad(image, (self.size, self.size), color=(124, 116, 104))
        return self.transform(image), int(row.label_id), str(row.image_id)
