"""Select a completed experiment by validation loss, before test export"""
import argparse
import json
from pathlib import Path
import shutil
import pandas as pd
import torch

from .data import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'models_image')
    args = parser.parse_args()
    rows = []
    manifest_hash = None
    selection_criterion = None
    for run in args.runs:
        checkpoint = torch.load(run / 'cnn_model.pt', map_location='cpu', weights_only=True)
        current_hash = checkpoint['manifest_sha256']
        current_criterion = checkpoint.get('selection_criterion', 'original_cross_entropy')
        if selection_criterion is not None and selection_criterion != current_criterion:
            raise ValueError('Cannot compare checkpoints selected with different validation protocols')
        selection_criterion = current_criterion
        if manifest_hash is not None and manifest_hash != current_hash:
            raise ValueError('Cannot compare experiments trained on different manifests')
        manifest_hash = current_hash
        history = pd.read_csv(run / 'results' / 'history.csv')
        rows.append(dict(run=str(run), frozen=checkpoint['config']['frozen'],
                         learning_rate=checkpoint['config']['lr'], epochs_completed=len(history),
                         selected_epoch=checkpoint['epoch'], val_loss=checkpoint['val_loss'],
                         val_accuracy=checkpoint['val_accuracy'], image_size=checkpoint['image_size'],
                         architecture=checkpoint.get('architecture', 'mobilenet_v2'),
                         dropout=checkpoint['config'].get('dropout', 0.2),
                         label_smoothing=checkpoint['config'].get('label_smoothing', 0.0),
                         freeze_batchnorm=checkpoint['config'].get('freeze_batchnorm', False),
                         init_checkpoint=checkpoint['config'].get('init_checkpoint')))
    summary = pd.DataFrame(rows).sort_values(['val_loss', 'run'])
    selected = Path(summary.iloc[0].run)
    if selected.resolve() == args.output.resolve():
        raise ValueError('Output must differ from experiment directories')
    args.output.mkdir(parents=True, exist_ok=True)
    results = args.output / 'results'
    results.mkdir(exist_ok=True)
    summary.to_csv(results / 'tuning_summary.csv', index=False)
    histories = results / 'experiment_histories'
    histories.mkdir(exist_ok=True)
    for run in args.runs:
        shutil.copy2(run / 'results' / 'history.csv', histories / f'{run.name}.csv')
    shutil.copy2(selected / 'cnn_model.pt', args.output / 'cnn_model.pt')
    for name in ['history.csv', 'learning_curves.png']:
        shutil.copy2(selected / 'results' / name, results / name)
    if (selected / 'results/class_recall_curves.png').exists():
        shutil.copy2(selected / 'results/class_recall_curves.png', results / 'class_recall_curves.png')
    rationale = 'Selected the lowest validation cross-entropy across the completed experiments; each run also selected its epoch by validation loss. No test predictions were used.'
    selection = dict(selected_run=str(selected), rationale=rationale,
                     manifest_sha256=manifest_hash, validation_protocol=selection_criterion, candidates=rows)
    (results / 'selection.json').write_text(json.dumps(selection, indent=2))
    print(summary.to_string(index=False))
    print(f'Selected: {selected}')


if __name__ == '__main__':
    main()
