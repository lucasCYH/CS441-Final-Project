"""Rebuild a metrics report without overwriting the reviewed analysis report"""
import argparse
import json
from pathlib import Path
import pandas as pd

from .data import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'models_image')
    parser.add_argument('--destination', type=Path, help='Default: results/RESULTS.regenerated.md')
    args = parser.parse_args()
    results = args.output / 'results'
    predictions = pd.read_csv(args.output / 'preds_cnn.csv')
    predictions['prediction'] = predictions[[f'prob_{i}' for i in range(8)]].to_numpy().argmax(1)
    predictions['correct'] = predictions.prediction == predictions.true_label
    timing = json.loads((results / 'inference_summary.json').read_text())
    selection = json.loads((results / 'selection.json').read_text())
    tuning = pd.read_csv(results / 'tuning_summary.csv')
    stress = pd.read_csv(results / 'stress_summary.csv')
    lines = ['# Role 3 — Recorded experiment metrics', '',
             'This summary is regenerated from the preserved final artifacts. See RESULTS.md for reviewed qualitative analysis.', '',
             f"Selected experiment: `{selection['selected_run']}`.", selection['rationale'], '',
             '## Validation comparison', '',
             '| Run | Learning rate | Selected epoch | Validation accuracy | Validation loss |',
             '| --- | ---: | ---: | ---: | ---: |']
    for row in tuning.itertuples():
        lines.append(f'| {Path(row.run).name} | {row.learning_rate} | {row.selected_epoch} | {row.val_accuracy:.2%} | {row.val_loss:.4f} |')
    lines += ['', '## Final predictions', '', '| Split | Images | Accuracy |', '| --- | ---: | ---: |']
    for split, group in predictions.groupby('split'):
        lines.append(f'| {split} | {len(group)} | {group.correct.mean():.2%} |')
    lines += ['', f"Model size: {timing['model_size_mb']:.2f} MB. Mean latency: {timing['mean_inference_ms']:.2f} ms; "
              f"median: {timing['median_inference_ms']:.2f} ms on `{timing['device']}`.",
              timing['latency_definition'], '', '## Artificial perturbations', '',
              '| Condition | Images | Accuracy |', '| --- | ---: | ---: |']
    for row in stress.itertuples():
        lines.append(f'| {row.condition} | {row.count} | {row.accuracy:.2%} |')
    lines += ['', 'All manifest conditions were normal/plain; real dim-light and cluttered-background subgroup '
              'accuracy cannot be inferred. Whole-image scale perturbations do not measure actual hand distance. '
              'Safety thresholding and cross-model comparisons belong to Role 4.', '',
              f"Manifest SHA-256: `{selection['manifest_sha256']}`.", '']
    destination = args.destination or results / 'RESULTS.regenerated.md'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text('\n'.join(lines))
    print(destination)


if __name__ == '__main__':
    main()
