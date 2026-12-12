"""Training-only hand composites using faces from existing training images."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .data import ROOT, load_image


class HandContextAugmenter:
    def __init__(self, assets, manifest, rotation=0, aspect_jitter=0):
        self.assets = Path(assets)
        self.index = json.loads((self.assets / 'index.json').read_text())
        if self.index['manifest_sha256'] != hashlib.sha256(Path(manifest).read_bytes()).hexdigest():
            raise ValueError('Context assets and manifest differ')
        self.cutout_root = ROOT / self.index['cutout_root']
        self.rotation = rotation
        self.aspect_jitter = aspect_jitter

    def __call__(self, image, raw, detected, image_id, label):
        relative = self.index['cutouts'].get(str(image_id))
        probability = .65 if label in (3, 4) else .25
        if detected and label != 7 and relative and random.random() < probability:
            # Match the coordinate bounds used by augmentation.make_cutout.
            points = np.asarray(raw).reshape(21, 3)[:, :2] * image.size
            low, high = points.min(0), points.max(0)
            padding = max(high - low) * .12
            x0, y0 = np.maximum(0, np.floor(low - padding)).astype(int)
            x1, y1 = np.minimum(image.size, np.ceil(high + padding)).astype(int)
            if x1 > x0 and y1 > y0:
                with Image.open(self.cutout_root / relative) as source:
                    hand = source.convert('RGBA').resize((x1-x0, y1-y0), Image.Resampling.BILINEAR)
                face = load_image(self.assets / random.choice(self.index['faces']))
                background = ImageOps.fit(face, image.size)
                background.paste(hand, (x0, y0), hand)
                image = background
        if label in (3, 4) and random.random() < .5:
            # Mirroring changes directional semantics; keep image, points and label aligned.
            image = ImageOps.mirror(image)
            raw = np.asarray(raw).copy().reshape(21, 3)
            raw[:, 0] = 1 - raw[:, 0]
            raw = raw.reshape(-1)
            label = 7 - label
        if (self.rotation or self.aspect_jitter) and detected and label != 7:
            # Pad before rotating to retain fingertips; transform the mask coordinates too.
            image.thumbnail((960, 960))
            if self.aspect_jitter:
                scale = np.exp(random.uniform(-self.aspect_jitter, self.aspect_jitter) / 2)
                image = image.resize((max(1, round(image.width * scale)),
                                      max(1, round(image.height / scale))), Image.Resampling.BILINEAR)
            padding = round(max(image.size) * .4)
            points = np.asarray(raw).copy().reshape(21, 3)
            pixels = points[:, :2] * image.size + padding
            image = ImageOps.expand(image, border=padding, fill=(124, 116, 104))
            center = np.array(image.size) / 2
            angle = random.uniform(-self.rotation, self.rotation)
            radians = np.deg2rad(angle)
            matrix = np.array([[np.cos(radians), np.sin(radians)],
                               [-np.sin(radians), np.cos(radians)]])
            points[:, :2] = ((pixels-center) @ matrix.T + center) / image.size
            image = image.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(124, 116, 104))
            raw = points.reshape(-1)
        return image, raw, label


def prepare(output, manifest, cutout_root, limit=80):
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(manifest)
    training = frame[frame.split == 'train']
    assets = json.loads((cutout_root / 'index.json').read_text())
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if assets['manifest_sha256'] != digest:
        raise ValueError('Cutouts and manifest differ')
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces, sources = [], []
    # Sample only training photos; validation/test photos are never opened.
    candidates = training[training.subject_id.str.startswith('hagrid_')].sample(frac=1, random_state=42)
    for row in candidates.itertuples():
        image = load_image(ROOT / row.filepath)
        image.thumbnail((640, 640))
        boxes = detector.detectMultiScale(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY),
                                         scaleFactor=1.15, minNeighbors=6, minSize=(40, 40))
        if len(boxes) != 1:
            continue
        x, y, width, height = boxes[0]
        filename = f'face_{len(faces):03d}.jpg'
        image.crop((x, y, x+width, y+height)).save(output / filename)
        faces.append(filename)
        sources.append(str(row.image_id))
        if len(faces) >= limit:
            break
    if not faces:
        raise ValueError('No usable training face crops found')
    train_ids = set(training.image_id.astype(str))
    cutouts = {key: value for key, value in assets['cutouts'].items() if key in train_ids}
    if any(not path.startswith('train/') for path in cutouts.values()):
        raise ValueError('Non-training cutout in context assets')
    record = dict(manifest_sha256=digest, cutout_root=str(cutout_root.relative_to(ROOT)),
                  cutouts=cutouts, faces=faces, face_source_ids=sources,
                  method='Training-only GrabCut hand over training face; mirror LEFT/RIGHT with label swap',
                  limitations='Approximate hand cutouts; synthetic composites are not a webcam benchmark')
    (output / 'index.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f'Prepared {len(faces)} training faces and {len(cutouts)} training cutouts', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data_pipeline/manifest.csv')
    parser.add_argument('--cutout-root', type=Path, default=ROOT / 'models_image/runs/composite_assets')
    args = parser.parse_args()
    prepare(args.output, args.manifest, args.cutout_root)
