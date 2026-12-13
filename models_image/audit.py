"""Audit per-class errors and controlled left/right input changes without retrain"""
import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader

from .data import ROOT, load_image, GestureDataset
from .inference import CNNPredictor


def class_metrics(frame, names, split, output):
    matrix = np.zeros((8, 8), dtype=int)
    np.add.at(matrix, (frame.true_label.to_numpy(), frame.prediction.to_numpy()), 1)
    support = matrix.sum(axis=1)
    precision = np.divide(matrix.diagonal(), matrix.sum(axis=0), out=np.zeros(8), where=matrix.sum(axis=0) != 0)
    recall = np.divide(matrix.diagonal(), support, out=np.zeros(8), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(8), where=precision + recall != 0)
    pd.DataFrame(matrix, index=names, columns=names).rename_axis('true_label').to_csv(output / f'{split}_confusion.csv')
    pd.DataFrame(dict(label_id=range(8), name=names, support=support, precision=precision, recall=recall, f1=f1)).to_csv(output / f'{split}_per_class.csv', index=False)
    normalized = np.divide(matrix, support[:, None], out=np.zeros((8, 8)), where=support[:, None] != 0)
    fig, axis = plt.subplots(figsize=(10, 9))
    plot = axis.imshow(normalized, vmin=0, vmax=1, cmap='Blues')
    for i in range(8):
        for j in range(8):
            if matrix[i, j]:
                axis.text(j, i, f'{matrix[i,j]}\n{normalized[i,j]:.1%}', ha='center', va='center', color='white' if normalized[i,j] > 0.5 else 'black', fontsize=8)
    axis.set(xticks=range(8), yticks=range(8), xticklabels=names, yticklabels=names,
             xlabel='Predicted class', ylabel='True class', title=f'{split}: counts and row percentages (existing dataset only)')
    plt.setp(axis.get_xticklabels(), rotation=45, ha='right')
    fig.colorbar(plot, ax=axis, label='Recall within each true class')
    fig.tight_layout()
    fig.savefig(output / f'{split}_confusion.png', dpi=140)
    plt.close(fig)


def predict_row(predictor, image, condition, expected, image_id):
    probabilities = predictor.predict_proba(image)
    prediction = int(probabilities.argmax())
    return dict(image_id=image_id, condition=condition, expected_label=expected,
                prediction=prediction, confidence=float(probabilities[prediction]), correct=prediction == expected)


def inspect_image(predictor, path):
    image = load_image(path)
    labels = predictor.labels
    variants = {'original_rgb': image, 'mirrored_rgb': ImageOps.mirror(image)}
    for name, variant in variants.items():
        probabilities, latency = predictor.predict_timed(variant)
        order = probabilities.argsort()[::-1]
        print(json.dumps(dict(input=name, inference_ms=latency, probabilities={labels[str(i)]['name']:float(probabilities[i]) for i in order}), indent=2))


def evaluate_domains(predictor, manifest, assets, output):
    names = [predictor.labels[str(i)]['name'] for i in range(8)]
    rows = []
    for condition in ['original', 'composite']:
        dataset = GestureDataset(manifest[manifest.split == 'val'], size=predictor.size,
                                 composite_assets=assets, composite_evaluation=condition == 'composite')
        loader = DataLoader(dataset, batch_size=32)
        records = []
        with torch.inference_mode():
            for images, labels, image_ids in loader:
                logits = predictor.model(images.to(predictor.device))
                probabilities = logits.softmax(1).cpu().numpy()
                losses = torch.nn.functional.cross_entropy(logits, labels.to(predictor.device), reduction='none').cpu().numpy()
                for image_id, label, probs, loss in zip(image_ids, labels.numpy(), probabilities, losses):
                    records.append(dict(image_id=image_id, condition=condition, true_label=int(label),
                                        prediction=int(probs.argmax()), loss=float(loss),
                                        **{f'prob_{i}':float(v) for i,v in enumerate(probs)}))
        table = pd.DataFrame(records)
        class_metrics(table, names, condition, output)
        table['correct'] = table.prediction == table.true_label
        table.to_csv(output / f'{condition}_predictions.csv', index=False)
        rows.append(dict(condition=condition, count=len(table), accuracy=float(table.correct.mean()),
                         cross_entropy=float(table.loss.mean())))
    pd.DataFrame(rows).to_csv(output / 'domain_summary.csv', index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data_pipeline/manifest.csv')
    parser.add_argument('--predictions', type=Path, default=ROOT / 'models_image/preds_cnn.csv')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'models_image/cnn_model.pt')
    parser.add_argument('--output', type=Path, help='Defaults to results/audit; extended diagnostics go to ignored runs/audit_diagnostics')
    parser.add_argument('--diagnostics', action='store_true', help='Also run source and synthetic directional checks locally')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--samples-per-class', type=int, default=10)
    parser.add_argument('--image', type=Path, help='Inspect a failed RGB image instead of running the dataset audit')
    parser.add_argument('--composite-assets', type=Path, help='Evaluate original and fixed background/scale validation domains')
    args = parser.parse_args()
    if args.output is None:
        destination = 'runs/audit_diagnostics' if args.diagnostics or args.composite_assets else 'results/audit'
        args.output = ROOT / 'models_image' / destination
    if args.samples_per_class < 1:
        parser.error('--samples-per-class must be positive')
    predictor = CNNPredictor(args.checkpoint, args.device)
    if args.image:
        inspect_image(predictor, args.image)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    names = [predictor.labels[str(i)]['name'] for i in range(8)]
    manifest = pd.read_csv(args.manifest)
    if args.composite_assets:
        if predictor.hand_crop or predictor.dual_views:
            parser.error('Composite-domain audit is for full-frame models; evaluate hand-crop inference on original images')
        evaluate_domains(predictor, manifest, args.composite_assets, args.output)
        return
    if (args.checkpoint.resolve() != (ROOT / 'models_image/cnn_model.pt').resolve()
            and args.predictions.resolve() == (ROOT / 'models_image/preds_cnn.csv').resolve()):
        parser.error('Provide matching --predictions for a non-default checkpoint, or use --composite-assets')
    predictions = pd.read_csv(args.predictions)
    predictions['prediction'] = predictions[[f'prob_{i}' for i in range(8)]].to_numpy().argmax(axis=1)
    for split in ['val', 'test']:
        class_metrics(predictions[predictions.split == split], names, split, args.output)
    if not args.diagnostics:
        print(f'Validation/test confusion matrices and per-class metrics saved to {args.output}')
        return
    manifest['source'] = np.where(manifest.subject_id.str.startswith('kaggle_anoshal'), 'anoshal', 'other')
    manifest.groupby(['split', 'label_id', 'source']).size().rename('count').to_csv(args.output / 'class_sources.csv')
    rows = []
    for label in [3, 4]:
        selected = manifest[(manifest.split == 'val') & (manifest.label_id == label)].head(args.samples_per_class)
        for sample in selected.itertuples():
            original = load_image(ROOT / sample.filepath)
            small = ImageOps.contain(original, (192, 144))
            canvas = Image.new('RGB', (640, 480), (124, 116, 104))
            x, y = (640 - small.width) // 2, (480 - small.height) // 2
            canvas.paste(small, (x, y))
            variants = [('original', original, label), ('mirrored', ImageOps.mirror(original), 7 - label),
                        ('small_hand', canvas, label),
                        ('wrong_rgb_bgr', Image.fromarray(np.asarray(original)[:, :, ::-1].copy()), label)]
            for condition, image, expected in variants:
                rows.append(predict_row(predictor, image, condition, expected, sample.image_id))
    controlled = pd.DataFrame(rows)
    controlled.to_csv(args.output / 'controlled_predictions.csv', index=False)
    summary = controlled.groupby('condition').agg(count=('correct', 'size'), correct=('correct', 'sum'), accuracy=('correct', 'mean'))
    summary.to_csv(args.output / 'controlled_summary.csv')
    record = dict(checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  predictions_sha256=hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
                  controlled_split='val', samples_per_direction=args.samples_per_class,
                  canvas_size=[640,480], maximum_hand_image_size=[192,144], neutral_background=[124,116,104],
                  notes=['Controlled inputs use the first validation samples; they are not real webcam frames or an independent benchmark.',
                         'Mirrored inputs should swap labels 3 and 4 under the configured unmirrored coordinate convention.',
                         'Anoshal subject IDs are generated by image-index buckets, not verified person IDs. Actual subject independence is unverified.',
                         'eval_and_robot/demo.py defaults to MLP; use --model cnn for CNN inference.'])
    (args.output / 'summary.json').write_text(json.dumps(record, indent=2))
    print(summary.to_string())
    print(f'Audit saved to {args.output}')


if __name__ == '__main__':
    main()
