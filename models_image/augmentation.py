"""Training-only background and appearance augmentation"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from .data import ROOT, load_image

EDGES = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
         (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
         (0,17),(17,18),(18,19),(19,20)]


def adjust_illumination(image, gains=(1, 1, 1), gamma=1.0):
    """Change white balance/exposure without changing spatial coordinates."""
    rgb = np.asarray(image.convert('RGB'), dtype=np.float32) / 255
    adjusted = np.power(np.clip(rgb * np.asarray(gains, dtype=np.float32), 0, 1), gamma)
    return Image.fromarray(np.rint(adjusted * 255).astype(np.uint8))


def appearance_augment(image):
    image = adjust_illumination(
        image, (random.uniform(.8, 1.3), random.uniform(.9, 1.1), random.uniform(.75, 1.25)),
        random.uniform(.75, 1.35))
    if random.random() < .15:
        image = ImageOps.grayscale(image).convert('RGB')
    if random.random() < .2:
        image = image.filter(ImageFilter.GaussianBlur(random.uniform(.3, 1.1)))
    return image


def make_cutout(image, raw):
    points = np.asarray(raw).reshape(21, 3)[:, :2] * [image.width, image.height]
    low, high = points.min(0), points.max(0)
    padding = max(high-low) * .12
    x0, y0 = np.maximum(0, np.floor(low-padding)).astype(int)
    x1, y1 = np.minimum([image.width,image.height], np.ceil(high+padding)).astype(int)
    if min(x1-x0,y1-y0) < 16:
        return None
    cropped = image.crop((x0,y0,x1,y1))
    scale = min(1.0, 320/max(cropped.size))
    if scale < 1:
        cropped = cropped.resize((max(1,round(cropped.width*scale)),max(1,round(cropped.height*scale))))
    coords = (points-[x0,y0])*scale
    rgb = np.asarray(cropped).copy()
    height,width = rgb.shape[:2]
    mask = np.full((height,width),cv2.GC_PR_BGD,np.uint8)
    hull = cv2.convexHull(np.rint(coords).astype(np.int32))
    cv2.fillConvexPoly(mask,hull,cv2.GC_PR_FGD)
    # Border background remains probable when a real finger touches an image edge.
    band = max(1,round(min(width,height)*.025))
    mask[:band,:]=cv2.GC_BGD
    mask[-band:,:]=cv2.GC_BGD
    mask[:,:band]=cv2.GC_BGD
    mask[:,-band:]=cv2.GC_BGD
    radius=max(1,round(min(width,height)*.012))
    for a,b in EDGES:
        cv2.line(mask,tuple(np.rint(coords[a]).astype(int)),tuple(np.rint(coords[b]).astype(int)),cv2.GC_FGD,2*radius)
    for point in coords:
        cv2.circle(mask,tuple(np.rint(point).astype(int)),radius,cv2.GC_FGD,-1)
    if not np.any(mask==cv2.GC_BGD):
        return None
    try:
        cv2.grabCut(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),mask,None,np.zeros((1,65)),np.zeros((1,65)),3,cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    alpha=np.where((mask==cv2.GC_FGD)|(mask==cv2.GC_PR_FGD),255,0).astype(np.uint8)
    fraction=float((alpha>0).mean())
    if not .05 <= fraction <= .92:
        return None
    alpha_image=Image.fromarray(alpha).filter(ImageFilter.GaussianBlur(.5))
    rgba=cropped.convert('RGBA')
    rgba.putalpha(alpha_image)
    return rgba


class BackgroundComposer:
    def __init__(self, assets, split, size=320):
        self.assets=Path(assets)
        self.index=json.loads((self.assets/'index.json').read_text())
        self.split=split
        self.size=size
        self.backgrounds=self.index['backgrounds'][split]

    def compose(self, image_id, original, rng, scale_range=(.25,.9)):
        relative=self.index['cutouts'].get(str(image_id))
        if relative is None:
            return original
        with Image.open(self.assets/relative) as source:
            cutout=source.convert('RGBA')
        if rng.random() < .5:
            # Equalize the very different source resolutions without changing pose.
            low_size=rng.randint(40,100)
            down=min(1.0,low_size/max(cutout.size))
            cutout=cutout.resize((max(1,round(cutout.width*down)),max(1,round(cutout.height*down))))
        if self.backgrounds and rng.random() < .85:
            background=load_image(ROOT/rng.choice(self.backgrounds))
            background=ImageOps.fit(background,(self.size,self.size))
            background=ImageEnhance.Brightness(background).enhance(rng.uniform(.55,1.4))
            if rng.random()<.4:
                background=background.filter(ImageFilter.GaussianBlur(rng.uniform(.5,2)))
        else:
            background=Image.new('RGB',(self.size,self.size),tuple(rng.randint(25,235) for _ in range(3)))
        factor=self.size*rng.uniform(*scale_range)/max(cutout.size)
        cutout=cutout.resize((max(1,round(cutout.width*factor)),max(1,round(cutout.height*factor))),Image.Resampling.LANCZOS)
        x=rng.randint(0,self.size-cutout.width)
        y=rng.randint(0,self.size-cutout.height)
        background.paste(cutout,(x,y),cutout)
        return background


def prepare(args):
    cv2.setNumThreads(1)
    frame=pd.read_csv(args.manifest)
    features=np.load(args.landmarks)
    args.output.mkdir(parents=True,exist_ok=True)
    tasks=[]
    for split in ['train','val']:
        lookup={str(i):(x,int(h)) for i,x,h in zip(features['id_'+split],features['X_'+split],features['hand_'+split])}
        (args.output/split).mkdir(exist_ok=True)
        for row in frame[frame.split==split].itertuples():
            vector,detected=lookup[row.image_id]
            if detected:
                tasks.append((row.image_id,row.filepath,vector,split))
    def process(task):
        image_id,path,vector,split=task
        destination=args.output/split/f'{image_id}.png'
        if not destination.exists():
            cv2.setRNGSeed(int(hashlib.sha256(image_id.encode()).hexdigest()[:7],16))
            result=make_cutout(load_image(ROOT/path),vector)
            if result is None:
                return None
            result.save(destination)
        return image_id,f'{split}/{image_id}.png'
    cutouts={}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for n,result in enumerate(executor.map(process,tasks),1):
            if result: cutouts[result[0]]=result[1]
            if n%500==0: print(f'Prepared {n}/{len(tasks)}; usable {len(cutouts)}',flush=True)
    backgrounds={split:frame[(frame.split==split)&(frame.subject_id=='none')&(frame.label_id==7)].filepath.tolist() for split in ['train','val']}
    if not all(backgrounds.values()):
        raise ValueError('Both splits need their own empty-background images')
    record=dict(cutouts=cutouts,backgrounds=backgrounds,
                manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                landmarks_sha256=hashlib.sha256(args.landmarks.read_bytes()).hexdigest(),
                method='Training/validation augmentation only: landmark-seeded GrabCut; no ROI or landmarks at inference')
    (args.output/'index.json').write_text(json.dumps(record,indent=2))
    print(f'Prepared {len(cutouts)} cutouts; split-local backgrounds { {k:len(v) for k,v in backgrounds.items()} }',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=ROOT/'data_pipeline/manifest.csv')
    parser.add_argument('--landmarks',type=Path,default=ROOT/'data_pipeline/landmarks_raw.npz')
    parser.add_argument('--output',type=Path,default=ROOT/'models_image/runs/composite_assets')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    prepare(args)


if __name__=='__main__':
    main()
