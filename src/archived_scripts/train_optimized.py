import os
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm

from data_loader import EEGDataset
from model import CNNLSTM, SimpleFFN
from features import extract_eeg_features
from utils import set_seed


def accuracy(preds, labels):
    preds = torch.argmax(preds, dim=1)
    return (preds == labels).float().mean().item()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True)
    p.add_argument('--labels-csv', required=True)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--num-classes', type=int, required=True)
    p.add_argument('--sfreq', type=float, default=250.0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default=None)
    p.add_argument('--feature-type', choices=['raw', 'bandpower'], default='raw')
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--dropout', type=float, default=0.5)
    return p.parse_args()


def collate_fn(batch):
    signals, labels = zip(*batch)
    n_channels = signals[0].shape[0]
    max_t = max(s.shape[1] for s in signals)
    arr = np.zeros((len(signals), n_channels, max_t), dtype=np.float32)
    for i, s in enumerate(signals):
        t = s.shape[1]
        arr[i, :, :t] = s
    return torch.from_numpy(arr), torch.tensor(labels, dtype=torch.long)


def collate_fn_bandpower(batch):
    """Collate for bandpower features (1D vectors)."""
    features, labels = zip(*batch)
    features = np.array(features, dtype=np.float32)
    labels = np.array(labels, dtype=np.int64)
    return torch.from_numpy(features), torch.tensor(labels, dtype=torch.long)


class BandpowerDataset(Dataset):
    """Wrapper to extract bandpower features on-the-fly."""
    def __init__(self, eeg_dataset, sfreq=250.0):
        self.eeg_dataset = eeg_dataset
        self.sfreq = sfreq
    
    def __len__(self):
        return len(self.eeg_dataset)
    
    def __getitem__(self, idx):
        sig, label = self.eeg_dataset[idx]
        # sig is (n_channels, n_times)
        features = extract_eeg_features(sig, sfreq=self.sfreq, feature_type='bandpower')
        return features, label


def main():
    args = parse_args()
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(args.seed)
    print(f'Device: {device}')

    # load dataset
    eeg_dataset = EEGDataset(args.data_dir, args.labels_csv, sfreq=args.sfreq, to_memory=False)
    indices = list(range(len(eeg_dataset)))
    labels_list = [eeg_dataset.entries[i][1] for i in indices]
    train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=args.seed, stratify=labels_list)

    from torch.utils.data import Subset
    
    if args.feature_type == 'bandpower':
        # wrap with feature extraction
        bp_dataset = BandpowerDataset(eeg_dataset, sfreq=args.sfreq)
        train_ds = Subset(bp_dataset, train_idx)
        val_ds = Subset(bp_dataset, val_idx)
        collate = collate_fn_bandpower
    else:
        train_ds = Subset(eeg_dataset, train_idx)
        val_ds = Subset(eeg_dataset, val_idx)
        collate = collate_fn

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    # compute class weights
    train_labels = np.array([eeg_dataset.entries[i][1] for i in train_idx])
    class_weights = compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels)
    class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
    print(f'Class weights: {class_weights}')

    # init model
    if args.feature_type == 'bandpower':
        sample_feat, _ = BandpowerDataset(eeg_dataset, args.sfreq)[0]
        input_size = sample_feat.shape[0]
        model = SimpleFFN(input_size=input_size, n_classes=args.num_classes, dropout=args.dropout)
    else:
        sample_sig, _ = eeg_dataset[0]
        n_channels = sample_sig.shape[0]
        model = CNNLSTM(n_channels=n_channels, n_classes=args.num_classes, dropout=args.dropout)
    
    model.to(device)
    print(f'Model: {model.__class__.__name__}')

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0
    patience = 20
    
    ckpt_dir = Path(args.data_dir) / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    metrics_log = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_acc = 0.0
        for x_batch, y_batch in tqdm(train_loader, desc=f'Train E{epoch}', disable=True):
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item() * x_batch.size(0)
            running_acc += accuracy(logits, y_batch) * x_batch.size(0)

        train_loss = running_loss / len(train_ds)
        train_acc = running_acc / len(train_ds)

        # validation
        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        with torch.no_grad():
            for x_batch, y_batch in tqdm(val_loader, desc=f'Val E{epoch}', disable=True):
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                logits = model(x_batch)
                loss = criterion(logits, y_batch)
                val_loss += loss.item() * x_batch.size(0)
                val_acc += accuracy(logits, y_batch) * x_batch.size(0)

        val_loss /= len(val_ds)
        val_acc /= len(val_ds)

        # log metrics
        metrics_log.append({
            'epoch': epoch,
            'train_loss': float(train_loss),
            'train_acc': float(train_acc),
            'val_loss': float(val_loss),
            'val_acc': float(val_acc),
            'lr': float(optimizer.param_groups[0]['lr'])
        })

        print(f'Epoch {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}')

        # LR scheduling
        scheduler.step(val_acc)

        # early stopping + checkpointing
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0
            path = ckpt_dir / f'best_{args.feature_type}.pth'
            torch.save({'epoch': epoch, 'model_state': model.state_dict(), 'val_acc': val_acc}, path)
            print(f'New best model saved (val_acc={val_acc:.4f})')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'Early stopping at epoch {epoch} (patience={patience})')
                break
    
    # save metrics log
    metrics_path = ckpt_dir / f'metrics_{args.feature_type}.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics_log, f, indent=2)
    print(f'Metrics saved to {metrics_path}')
    print(f'Best val_acc: {best_val_acc:.4f} at epoch {best_epoch}')

    # Optionally run visualization scripts to show training results
    try:
        show_viz = getattr(args, 'show_viz', True)
    except Exception:
        show_viz = True
    if show_viz:
        import subprocess, sys
        script_dir = os.path.dirname(__file__)
        trainers = [
            (os.path.join(script_dir, 'plot_training_metrics.py'), ['--data-dir', args.data_dir]),
            (os.path.join(script_dir, 'evaluate.py'), ['--data-dir', args.data_dir, '--labels-csv', args.labels_csv, '--num-classes', str(args.num_classes)]),
            (os.path.join(script_dir, 'plot_eeg_samples.py'), ['--data-dir', args.data_dir, '--labels-csv', args.labels_csv, '--n-samples', '2'])
        ]
        for script, extra_args in trainers:
            try:
                print(f'Running viz: {script} {' '.join(extra_args)}')
                subprocess.run([sys.executable, script] + extra_args, check=False)
            except Exception as e:
                print('Failed to run viz', script, e)

if __name__ == '__main__':
    main()
