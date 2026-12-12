"""Prediction handoff, learning curves, subgroup errors and scale stress tests"""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageOps

from .data import ROOT, load_image, read_manifest
from .inference import CNNPredictor


def plot_history(output):
    results = output / 'results'
    history = pd.read_csv(results / 'history.csv')
    checkpoint = torch.load(output / 'cnn_model.pt', map_location='cpu', weights_only=True)
    smoothing = checkpoint['config'].get('label_smoothing', 0.0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric in zip(axes, ['loss', 'accuracy']):
        for split in ['train', 'val']:
            label = f'train (smoothing={smoothing})' if metric == 'loss' and split == 'train' and smoothing else split
            if metric == 'loss' and split == 'train' and 'train_finger_loss' in history:
                label = 'train total (CE + finger loss)'
            if metric == 'loss' and split == 'train' and 'train_consistency_loss' in history:
                label = 'train total (CE + feature consistency)'
            if split == 'val' and 'val_loss_composite' in history:
                label = 'val joint' if metric == 'loss' else 'val original'
            axis.plot(history.epoch, history[f'{split}_{metric}'], label=label)
        if metric == 'loss' and 'train_classification_loss' in history:
            axis.plot(history.epoch, history.train_classification_loss, label=f'train CE (smoothing={smoothing})')
        if 'val_loss_composite' in history:
            if metric == 'loss':
                axis.plot(history.epoch, history.val_loss_original, label='val original')
            axis.plot(history.epoch, history[f'val_{metric}_composite'], label='val changed background/scale')
        axis.set(xlabel='Epoch', ylabel=metric)
        axis.legend()
    fig.tight_layout()
    fig.savefig(results / 'learning_curves.png')
    plt.close(fig)
    if 'val_composite_recall_0' in history:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for axis, prefix, title in zip(axes, ['val_recall_', 'val_composite_recall_'], ['Original validation', 'Changed background / scale']):
            for label in range(8):
                axis.plot(history.epoch, history[f'{prefix}{label}'], label=checkpoint['labels'][str(label)]['name'])
            axis.set(xlabel='Epoch', ylabel='Recall', ylim=(0, 1.02), title=title)
            axis.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(results / 'class_recall_curves.png')
        plt.close(fig)


def export_predictions(checkpoint, frame, root, output, device='auto'):
    results = output / 'results'
    results.mkdir(parents=True, exist_ok=True)
    predictor = CNNPredictor(checkpoint, device)
    selected = frame[frame.split.isin(['val', 'test'])]
    predictor.predict_proba(Path(root) / selected.iloc[0].filepath)  # warmup excluded
    rows = []
    for row in selected.itertuples():
        probabilities, latency = predictor.predict_timed(Path(root) / row.filepath)
        rows.append(dict(image_id=row.image_id, split=row.split, true_label=row.label_id, hand_detected=1,
                         **{f'prob_{i}': float(p) for i, p in enumerate(probabilities)}, inference_ms=latency))
    predictions = pd.DataFrame(rows)
    predictions.to_csv(output / 'preds_cnn.csv', index=False)
    summary = {'model_size_mb': Path(checkpoint).stat().st_size / 1e6, 'device': str(predictor.device),
               'latency_definition': 'single image, includes decoding/preprocessing/transfer/forward/softmax; warmup excluded'
                   + ('; includes fresh hand localization and both CNN views' if predictor.dual_views else ''),
               'mean_inference_ms': float(predictions.inference_ms.mean()),
               'median_inference_ms': float(predictions.inference_ms.median())}
    (results / 'inference_summary.json').write_text(json.dumps(summary, indent=2))
    predictor.close()


def analyze(frame, root, output, include_stress=True):
    results = output / 'results'
    results.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv(output / 'preds_cnn.csv')
    merged = predictions.merge(frame, on=['image_id', 'split'], validate='one_to_one')
    merged['prediction'] = merged[[f'prob_{i}' for i in range(8)]].to_numpy().argmax(1)
    merged['correct'] = merged.prediction == merged.true_label
    groups = []
    for split in ['val', 'test']:
        subset = merged[merged.split == split]
        for field in ['lighting', 'background']:
            for value, group in subset.groupby(field):
                groups.append(dict(split=split, condition=field, value=value, count=len(group), accuracy=float(group.correct.mean())))
    pd.DataFrame(groups).to_csv(results / 'robustness_groups.csv', index=False)
    errors = merged[~merged.correct].copy()
    errors['confidence'] = errors[[f'prob_{i}' for i in range(8)]].max(axis=1)
    errors.to_csv(results / 'error_cases.csv', index=False)
    examples = errors.sort_values('confidence', ascending=False).head(12)
    if len(examples):
        fig, axes = plt.subplots(3, 4, figsize=(12, 9), squeeze=False)
        for axis in axes.flat:
            axis.axis('off')
        for axis, row in zip(axes.flat, examples.itertuples()):
            axis.imshow(load_image(Path(root) / row.filepath))
            axis.set_title(f'{row.image_id}: {row.true_label} → {row.prediction}\n{row.lighting}/{row.background}, p={row.confidence:.2f}', fontsize=8)
        fig.tight_layout()
        fig.savefig(results / 'representative_errors.png')
        plt.close(fig)
    if not include_stress:
        return
    # Fixed held-out stress conditions, never used for checkpoint selection.
    predictor = CNNPredictor(output / 'cnn_model.pt', device='cpu')
    stress = []
    for row in frame[frame.split == 'test'].itertuples():
        image = load_image(Path(root) / row.filepath)
        for condition in ['original', 'dim_0.5', 'scale_0.65']:
            variant = image
            if condition == 'dim_0.5':
                variant = ImageEnhance.Brightness(image).enhance(0.5)
            elif condition == 'scale_0.65':
                variant = Image.new('RGB', image.size, (124, 116, 104))
                small = image.resize((max(1, int(image.width * .65)), max(1, int(image.height * .65))))
                variant.paste(small, ((image.width - small.width) // 2, (image.height - small.height) // 2))
            prediction = int(predictor.predict_proba(variant).argmax())
            stress.append(dict(image_id=row.image_id, condition=condition, true_label=row.label_id, prediction=prediction, correct=prediction == row.label_id))
    stress = pd.DataFrame(stress)
    stress.to_csv(results / 'stress_predictions.csv', index=False)
    stress.groupby('condition').agg(count=('correct', 'size'), accuracy=('correct', 'mean')).to_csv(results / 'stress_summary.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data_pipeline/manifest.csv')
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=ROOT / 'models_image')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--skip-stress', action='store_true', help='Export the chosen model and errors without extra held-out image perturbations')
    args = parser.parse_args()
    frame = read_manifest(args.manifest, args.root)
    export_predictions(args.output / 'cnn_model.pt', frame, args.root, args.output, args.device)
    analyze(frame, args.root, args.output, include_stress=not args.skip_stress)


if __name__ == '__main__':
    main()
