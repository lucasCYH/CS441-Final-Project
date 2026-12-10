"""Train on train, select checkpoints on val, export val/test once selected"""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import ROOT, GestureDataset, read_manifest
from .model import build_model, choose_device


def run_epoch(model, loader, criterion, device, optimizer=None, frozen=False):
    model.train(optimizer is not None)
    if frozen:
        model.features.eval()  # Do not update frozen backbone BatchNorm statistics.
    total_loss = loss_weight = correct = count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels, _ in loader:
            images, labels = images.to(device), labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            batch_weight = len(labels) if criterion.weight is None else criterion.weight[labels].sum().item()
            total_loss += loss.item() * batch_weight
            loss_weight += batch_weight
            correct += (logits.argmax(1) == labels).sum().item()
            count += len(labels)
    return total_loss / loss_weight, correct / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data_pipeline/manifest.csv')
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=ROOT / 'models_image')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--lr', type=float, default=0.0003)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--frozen', action='store_true')
    parser.add_argument('--no-pretrained', action='store_true', help='Offline/smoke training only; default uses ImageNet weights')
    parser.add_argument('--class-weights', action='store_true')
    parser.add_argument('--skip-export', action='store_true', help='Tune using train/val only; export test only after selecting a configuration')
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1 or args.image_size < 32 or args.lr <= 0:
        parser.error('Positive epochs, patience, batch size, lr and image-size >= 32 required')
    frame = read_manifest(args.manifest, args.root)
    train = frame[frame.split == 'train']
    if set(train.label_id) != set(range(8)):
        raise ValueError('Training data must contain all eight classes')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    loaders = {
        split: DataLoader(GestureDataset(frame[frame.split == split], args.root, args.image_size, split == 'train'),
                          batch_size=args.batch_size, shuffle=split == 'train', num_workers=args.workers)
        for split in ('train', 'val')
    }
    model = build_model(not args.no_pretrained, args.frozen).to(device)
    weights = None
    if args.class_weights:
        counts = np.bincount(train.label_id.to_numpy(), minlength=8)
        weights = torch.tensor(len(train) / (8 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0001)
    args.output.mkdir(parents=True, exist_ok=True)
    results = args.output / 'results'
    results.mkdir(exist_ok=True)
    history, best, stale = [], float('inf'), 0
    labels = json.loads((ROOT / 'config/labels.json').read_text())
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, loaders['train'], criterion, device, optimizer, args.frozen)
        val_loss, val_acc = run_epoch(model, loaders['val'], criterion, device)
        history.append(dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_acc, val_loss=val_loss, val_accuracy=val_acc))
        print(json.dumps(history[-1]), flush=True)
        if val_loss < best:
            best, stale = val_loss, 0
            torch.save({'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
                        'image_size': args.image_size, 'labels': labels, 'epoch': epoch,
                        'val_loss': val_loss, 'val_accuracy': val_acc,
                        'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                        'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}},
                       args.output / 'cnn_model.pt')
        else:
            stale += 1
        with (results / 'history.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        if stale >= args.patience:
            break
    from .report import plot_history, export_predictions, analyze
    plot_history(args.output)
    if not args.skip_export:
        export_predictions(args.output / 'cnn_model.pt', frame, args.root, args.output, args.device)
        analyze(frame, args.root, args.output)


if __name__ == '__main__':
    main()
