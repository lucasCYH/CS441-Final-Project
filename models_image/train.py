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


def run_epoch(model, loader, criterion, device, optimizer=None, frozen=False, freeze_batchnorm=False, confusion=None,
              finger_weight=3.0, loss_breakdown=None, consistency_weight=.25):
    model.train(optimizer is not None)
    if frozen:
        model.features.eval()  # Do not update frozen backbone BatchNorm statistics.
    if optimizer is not None and freeze_batchnorm:
        for layer in model.modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                layer.eval()
    total_loss = loss_weight = correct = count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            images, labels, _ = batch[:3]
            images, labels = images.to(device), labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            auxiliary = images.new_zeros(())
            consistency = images.new_zeros(())
            if optimizer is not None and images.ndim == 5:
                if images.shape[1] != 2:
                    raise ValueError('Paired training requires exactly two views')
                pooled = torch.nn.functional.adaptive_avg_pool2d(model.features(images.flatten(0, 1)), (1, 1)).flatten(1)
                first, second = pooled.reshape(len(labels), 2, -1).unbind(1)
                consistency = (1 - torch.nn.functional.cosine_similarity(first, second)).mean()
                logits = model.classifier(pooled)
                labels = labels.repeat_interleave(2)
            elif optimizer is not None and len(batch) == 5:
                pooled = torch.nn.functional.adaptive_avg_pool2d(model.features(images), (1, 1)).flatten(1)
                logits = model.classifier(pooled)
                valid = batch[4].to(device).bool()
                if valid.any():
                    estimates = model.finger_head(pooled).sigmoid()
                    auxiliary = torch.nn.functional.smooth_l1_loss(estimates[valid], batch[3].to(device)[valid])
            else:
                logits = model(images)
            classification = criterion(logits, labels)
            loss = classification + finger_weight * auxiliary + consistency_weight * consistency
            if loss_breakdown is not None:
                loss_breakdown['classification'] = loss_breakdown.get('classification', 0) + classification.item() * len(labels)
                loss_breakdown['finger'] = loss_breakdown.get('finger', 0) + auxiliary.item() * len(labels)
                loss_breakdown['consistency'] = loss_breakdown.get('consistency', 0) + consistency.item() * len(labels)
                loss_breakdown['count'] = loss_breakdown.get('count', 0) + len(labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            batch_weight = len(labels) if criterion.weight is None else criterion.weight[labels].sum().item()
            total_loss += loss.item() * batch_weight
            loss_weight += batch_weight
            correct += (logits.argmax(1) == labels).sum().item()
            count += len(labels)
            if confusion is not None:
                np.add.at(confusion, (labels.detach().cpu().numpy(), logits.argmax(1).detach().cpu().numpy()), 1)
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
    parser.add_argument('--head-lr-multiplier', type=float, default=1.0, help='Optional higher learning rate for a new classifier head')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--architecture', choices=['mobilenet_v2', 'resnet18', 'resnet18_spatial'], default='mobilenet_v2')
    parser.add_argument('--frozen', action='store_true')
    parser.add_argument('--no-pretrained', action='store_true', help='Offline/smoke training only; default uses ImageNet weights')
    parser.add_argument('--class-weights', action='store_true')
    parser.add_argument('--skip-export', action='store_true', help='Tune using train/val only; export test only after selecting a configuration')
    parser.add_argument('--init-checkpoint', type=Path, help='Continue from a saved model without changing the source checkpoint')
    parser.add_argument('--init-backbone-only', action='store_true', help='Transfer only matching backbone weights; initialize a new classification head')
    parser.add_argument('--freeze-batchnorm', action='store_true', help='Keep BatchNorm running statistics fixed while fine-tuning')
    parser.add_argument('--reduce-lr', action='store_true', help='Halve learning rate after two epochs without improved validation loss')
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--label-smoothing', type=float, default=0.0, help='Training loss smoothing; validation loss remains unsmoothed')
    parser.add_argument('--composite-assets', type=Path, help='Training-only foreground/background augmentation cache')
    parser.add_argument('--finger-supervision', action='store_true', help='Train an auxiliary finger-extension head; omitted at inference')
    parser.add_argument('--finger-weight', type=float, default=3.0)
    parser.add_argument('--landmarks', type=Path, default=ROOT/'data_pipeline/landmarks_raw.npz')
    parser.add_argument('--hand-crop', action='store_true', help='Train/validate on padded hand crops from existing landmarks; use matching inference preprocessing')
    parser.add_argument('--paired-views', action='store_true', help='MobileNetV2: original/composite views with feature consistency during training only')
    parser.add_argument('--consistency-weight', type=float, default=.25)
    parser.add_argument('--appearance-augmentation', action='store_true', help='Training-only white-balance/gamma, grayscale and mild blur augmentation')
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1 or args.image_size < 32 or args.lr <= 0:
        parser.error('Positive epochs, patience, batch size, lr and image-size >= 32 required')
    if not 0 <= args.dropout < 1 or not 0 <= args.label_smoothing < 1:
        parser.error('Dropout and label smoothing must be in [0, 1)')
    if args.finger_weight < 0:
        parser.error('--finger-weight must be nonnegative')
    if args.head_lr_multiplier <= 0:
        parser.error('--head-lr-multiplier must be positive')
    if args.hand_crop and args.composite_assets:
        parser.error('--hand-crop and --composite-assets are separate preprocessing experiments')
    if args.init_backbone_only and args.init_checkpoint is None:
        parser.error('--init-backbone-only requires --init-checkpoint')
    if args.architecture == 'resnet18_spatial' and args.finger_supervision:
        parser.error('Finger auxiliary supervision is supported only for the global-pooling architectures')
    if args.consistency_weight < 0:
        parser.error('--consistency-weight must be nonnegative')
    if args.paired_views and (args.architecture != 'mobilenet_v2' or not args.composite_assets or args.hand_crop or args.finger_supervision):
        parser.error('--paired-views requires MobileNetV2 and composite assets, without hand-crop/finger auxiliary modes')
    frame = read_manifest(args.manifest, args.root)
    train = frame[frame.split == 'train']
    if set(train.label_id) != set(range(8)):
        raise ValueError('Training data must contain all eight classes')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    loaders = {
        split: DataLoader(GestureDataset(frame[frame.split == split], args.root, args.image_size, split == 'train', args.composite_assets,
                                        finger_supervision=args.finger_supervision and split == 'train', landmarks_path=args.landmarks,
                                        hand_crop=args.hand_crop, paired_views=args.paired_views and split == 'train',
                                        appearance=args.appearance_augmentation and split == 'train'),
                          batch_size=args.batch_size, shuffle=split == 'train', num_workers=args.workers)
        for split in ('train', 'val')
    }
    composite_loader = None
    if args.composite_assets:
        asset_index = json.loads((args.composite_assets / 'index.json').read_text())
        if asset_index['manifest_sha256'] != hashlib.sha256(args.manifest.read_bytes()).hexdigest():
            raise ValueError('Composite assets and training manifest differ')
        composite_loader = DataLoader(GestureDataset(frame[frame.split == 'val'], args.root, args.image_size,
                                                    composite_assets=args.composite_assets, composite_evaluation=True),
                                      batch_size=args.batch_size, num_workers=args.workers)
    source = None
    if args.init_checkpoint:
        if args.init_checkpoint.resolve() == (args.output / 'cnn_model.pt').resolve():
            parser.error('Use a new output directory to preserve the source checkpoint')
        source = torch.load(args.init_checkpoint, map_location='cpu', weights_only=True)
        if source.get('architecture', 'mobilenet_v2') != args.architecture and not args.init_backbone_only:
            parser.error('Initial checkpoint architecture must match --architecture')
        if source['manifest_sha256'] != hashlib.sha256(args.manifest.read_bytes()).hexdigest():
            raise ValueError('Initial checkpoint and training manifest differ')
    model = build_model(not args.no_pretrained and source is None, args.frozen, args.architecture)
    if source is not None:
        if args.init_backbone_only:
            backbone = {key.removeprefix('features.'):value for key,value in source['state_dict'].items() if key.startswith('features.')}
            model.features.load_state_dict(backbone)
        else:
            model.load_state_dict(source['state_dict'])
    for layer in model.classifier:
        if isinstance(layer, nn.Dropout):
            layer.p = args.dropout
    if args.finger_supervision:
        model.finger_head = nn.Sequential(nn.Linear(model.last_channel, 128), nn.ReLU(), nn.Linear(128, 5))
    model.to(device)
    weights = None
    if args.class_weights:
        counts = np.bincount(train.label_id.to_numpy(), minlength=8)
        weights = torch.tensor(len(train) / (8 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)
    validation_criterion = nn.CrossEntropyLoss(weight=weights)
    groups = [{'params':[p for name,p in model.named_parameters() if p.requires_grad and not name.startswith('finger_head.')]}]
    if args.head_lr_multiplier != 1:
        groups = [
            {'params':[p for p in model.features.parameters() if p.requires_grad]},
            {'params':model.classifier.parameters(), 'lr':args.lr * args.head_lr_multiplier}]
    if args.finger_supervision:
        groups.append({'params':model.finger_head.parameters(), 'lr':args.lr * 10})
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5) if args.reduce_lr else None
    args.output.mkdir(parents=True, exist_ok=True)
    results = args.output / 'results'
    results.mkdir(exist_ok=True)
    history, best, stale = [], float('inf'), 0
    labels = json.loads((ROOT / 'config/labels.json').read_text())
    for epoch in range(1, args.epochs + 1):
        breakdown = {} if args.finger_supervision or args.paired_views else None
        train_loss, train_acc = run_epoch(model, loaders['train'], criterion, device, optimizer, args.frozen, args.freeze_batchnorm,
                                         finger_weight=args.finger_weight, loss_breakdown=breakdown,
                                         consistency_weight=args.consistency_weight)
        val_confusion = np.zeros((8, 8), dtype=int)
        val_loss, val_acc = run_epoch(model, loaders['val'], validation_criterion, device, confusion=val_confusion)
        original_loss = val_loss
        metrics = dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_acc, val_loss=val_loss, val_accuracy=val_acc)
        if breakdown is not None:
            metrics['train_classification_loss'] = breakdown['classification']/breakdown['count']
            if args.finger_supervision:
                metrics['train_finger_loss'] = breakdown['finger']/breakdown['count']
            if args.paired_views:
                metrics['train_consistency_loss'] = breakdown['consistency']/breakdown['count']
        if composite_loader is not None:
            composite_confusion = np.zeros((8, 8), dtype=int)
            composite_loss, composite_acc = run_epoch(model, composite_loader, validation_criterion, device, confusion=composite_confusion)
            val_loss = (original_loss + composite_loss) / 2
            metrics.update(val_loss=val_loss, val_loss_original=original_loss,
                           val_loss_composite=composite_loss, val_accuracy_composite=composite_acc)
        for label in range(8):
            metrics[f'val_recall_{label}'] = float(val_confusion[label, label] / max(1, val_confusion[label].sum()))
            if composite_loader is not None:
                metrics[f'val_composite_recall_{label}'] = float(composite_confusion[label, label] / max(1, composite_confusion[label].sum()))
        history.append(metrics)
        if scheduler is not None:
            scheduler.step(val_loss)
        print(json.dumps(history[-1]), flush=True)
        if val_loss < best:
            best, stale = val_loss, 0
            torch.save({'state_dict': {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith('finger_head.')},
                        'image_size': args.image_size, 'architecture': args.architecture, 'labels': labels, 'epoch': epoch,
                        'val_loss': val_loss, 'val_accuracy': val_acc,
                        'selection_criterion': 'mean_original_and_composite_cross_entropy' if composite_loader is not None else 'original_cross_entropy',
                        'val_confusion': val_confusion.tolist(),
                        'val_composite_confusion': composite_confusion.tolist() if composite_loader is not None else None,
                        'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                        'init_checkpoint_sha256': hashlib.sha256(args.init_checkpoint.read_bytes()).hexdigest() if args.init_checkpoint else None,
                        'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}},
                       args.output / 'cnn_model.pt')
            if args.finger_supervision:
                torch.save({'state_dict':{k:v.cpu() for k,v in model.finger_head.state_dict().items()},'epoch':epoch},
                           args.output/'finger_head.pt')
        else:
            stale += 1
        with (results / 'history.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0]), lineterminator='\n')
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
