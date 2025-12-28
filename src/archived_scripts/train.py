import os
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from data_loader import EEGDataset
from model import CNNLSTM
from utils import set_seed


def accuracy(preds, labels):
    preds = torch.argmax(preds, dim=1)
    return (preds == labels).float().mean().item()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True)
    p.add_argument('--labels-csv', required=True)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--num-classes', type=int, required=True)
    p.add_argument('--sfreq', type=float, default=250.0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default=None)
    return p.parse_args()


def collate_fn(batch):
    # signals may have different length; here we pad to max length in batch along time axis
    signals, labels = zip(*batch)
    # signals: list of arrays (n_channels, n_times)
    n_channels = signals[0].shape[0]
    max_t = max(s.shape[1] for s in signals)
    arr = np.zeros((len(signals), n_channels, max_t), dtype=np.float32)
    for i, s in enumerate(signals):
        t = s.shape[1]
        arr[i, :, :t] = s
    return torch.from_numpy(arr), torch.tensor(labels, dtype=torch.long)


def main():
    args = parse_args()
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(args.seed)

    dataset = EEGDataset(args.data_dir, args.labels_csv, sfreq=args.sfreq, to_memory=False)
    indices = list(range(len(dataset)))
    train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=args.seed, stratify=[dataset.entries[i][1] for i in indices])

    from torch.utils.data import Subset
    train_ds = Subset(dataset, train_idx)
    val_ds = Subset(dataset, val_idx)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    # infer n_channels from one example
    sample_sig, _ = dataset[0]
    n_channels = sample_sig.shape[0]

    model = CNNLSTM(n_channels=n_channels, n_classes=args.num_classes)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_acc = 0.0
    ckpt_dir = Path(args.data_dir) / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    metrics_log = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_acc = 0.0
        for x_batch, y_batch in tqdm(train_loader, desc=f'Train E{epoch}'):
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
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
            for x_batch, y_batch in tqdm(val_loader, desc=f'Val E{epoch}'):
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
            'val_acc': float(val_acc)
        })

        print(f'Epoch {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            path = ckpt_dir / 'best.pth'
            torch.save({'epoch': epoch, 'model_state': model.state_dict(), 'val_acc': val_acc}, path)
            print(f'New best model saved to {path} (val_acc={val_acc:.4f})')
    
    # save metrics log
    metrics_path = ckpt_dir / 'metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics_log, f, indent=2)
    print(f'Metrics saved to {metrics_path}')


if __name__ == '__main__':
    main()
