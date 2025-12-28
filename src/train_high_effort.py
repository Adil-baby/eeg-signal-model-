import os
import argparse
from datetime import datetime
from pathlib import Path
import random
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset, random_split

try:
    from src.data_loader import EEGDataset
    from src.features import extract_eeg_features
    from src.model import SimpleFFN
except Exception:
    # fallback when running as a script from project root
    from data_loader import EEGDataset
    from features import extract_eeg_features
    from model import SimpleFFN


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mixup_data(x, y, alpha=0.4):
    if alpha <= 0:
        return x, y, 1.0
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size()[0]
    index = torch.randperm(batch_size)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, preds, y_a, y_b, lam):
    return lam * criterion(preds, y_a) + (1 - lam) * criterion(preds, y_b)


class InMemoryBandpowerDataset(Dataset):
    def __init__(self, data_dir, labels_csv, sfreq=250.0):
        self.eeg = EEGDataset(data_dir, labels_csv, sfreq=sfreq)
        self.features = []
        self.labels = []
        n_total = len(self.eeg)
        print(f"Building in-memory bandpower features for {n_total} samples...")
        for i in range(n_total):
            if (i + 1) % 50 == 0:
                print(f"  processing sample {i+1}/{n_total}...")
            sig, label = self.eeg[i]
            feat = extract_eeg_features(sig, sfreq=sfreq, feature_type='bandpower')
            self.features.append(feat.astype(np.float32))
            self.labels.append(int(label))
        self.features = np.stack(self.features) if len(self.features) > 0 else np.zeros((0,0), dtype=np.float32)
        self.labels = np.array(self.labels, dtype=np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def train_one(model, optimizer, criterion, loader, device, mixup_alpha=0.2):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        if mixup_alpha > 0:
            x, y_a, y_b, lam = mixup_data(x, y, alpha=mixup_alpha)
            x = x.to(device)
            y_a = y_a.to(device)
            y_b = y_b.to(device)
            preds = model(x)
            loss = mixup_criterion(criterion, preds, y_a, y_b, lam)
        else:
            preds = model(x)
            loss = criterion(preds, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        total += x.size(0)
        preds_labels = preds.argmax(dim=1)
        # when mixup used, preds_labels not directly comparable; skip accuracy for that batch
        if mixup_alpha == 0:
            total_correct += (preds_labels == y).sum().item()
    avg_loss = total_loss / total
    train_acc = total_correct / total if mixup_alpha == 0 else 0.0
    return avg_loss, train_acc


def evaluate_model(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    acc = (all_preds == all_labels).mean()
    return acc, all_labels, all_preds


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True)
    p.add_argument('--labels-csv', default='labels.csv')
    p.add_argument('--n-models', type=int, default=5)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--device', default=None)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    run_dir = Path(args.data_dir) / 'checkpoints' / f'run_{timestamp}_high_effort'
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Saving outputs to: {run_dir}")

    set_seed(args.seed)

    dataset = InMemoryBandpowerDataset(args.data_dir, args.labels_csv, sfreq=250.0)
    X = torch.tensor(dataset.features)
    y = torch.tensor(dataset.labels)

    # Create full loader for final evaluation
    full_loader = DataLoader(TensorDataset(X, y), batch_size=args.batch_size, shuffle=False)

    n_samples = len(dataset)
    # We'll use a train/val split for each model to encourage diversity
    val_pct = 0.15
    val_size = max(1, int(n_samples * val_pct))
    train_size = n_samples - val_size

    model_paths = []
    histories = []

    for m in range(args.n_models):
        seed = args.seed + m * 13
        set_seed(seed)
        print(f"\n=== Training model {m+1}/{args.n_models} (seed={seed}) ===")

        # Create train/val split
        indices = np.arange(n_samples)
        np.random.shuffle(indices)
        train_idx = indices[:train_size]
        val_idx = indices[train_size:]

        X_train = X[train_idx]
        y_train = y[train_idx]
        X_val = X[val_idx]
        y_val = y[val_idx]

        train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=args.batch_size, shuffle=False)

        input_size = X.shape[1]
        model = SimpleFFN(input_size=input_size, n_classes=len(np.unique(dataset.labels)), dropout=0.4)
        model.to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=8)
        criterion = nn.CrossEntropyLoss()

        best_val = 0.0
        best_state = model.state_dict()  # initialize to current weights to avoid None
        history = []
        patience = 40
        no_improve = 0

        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = train_one(model, optimizer, criterion, train_loader, device, mixup_alpha=0.2)
            val_acc, _, _ = evaluate_model(model, val_loader, device)
            val_loss = 0.0
            scheduler.step(1 - val_acc)

            history.append({'epoch': epoch, 'train_loss': float(train_loss), 'train_acc': float(train_acc), 'val_acc': float(val_acc)})

            print(f"Model {m+1} Epoch {epoch:03d} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} val_acc={val_acc:.4f}")

            if val_acc > best_val:
                best_val = val_acc
                best_state = model.state_dict()
                no_improve = 0
            else:
                no_improve += 1

            if no_improve >= patience:
                print(f"Early stopping model {m+1} at epoch {epoch} (no improvement {no_improve} epochs)")
                break

        # save best model
        model_file = run_dir / f'model_{m+1}_best.pth'
        torch.save({'model_state': best_state, 'seed': seed}, model_file)
        model_paths.append(model_file)
        histories.append(history)

        # save per-model training plot
        epochs = [h['epoch'] for h in history]
        train_losses = [h['train_loss'] for h in history]
        val_accs = [h['val_acc'] for h in history]
        plt.figure(figsize=(8,4))
        plt.subplot(1,2,1)
        plt.plot(epochs, train_losses, label='train_loss')
        plt.xlabel('Epoch')
        plt.title(f'Model {m+1} Training Loss')
        plt.legend()
        plt.subplot(1,2,2)
        plt.plot(epochs, val_accs, label='val_acc')
        plt.xlabel('Epoch')
        plt.title(f'Model {m+1} Val Acc')
        plt.legend()
        plt.tight_layout()
        plt.savefig(run_dir / f'model_{m+1}_training_plot.png', dpi=150)
        plt.close()

    # Ensemble evaluation on full dataset
    print('\n=== Ensemble evaluation ===')
    # load models and compute average probs
    probs_sum = None
    for pth in model_paths:
        ck = torch.load(pth, map_location=device)
        model = SimpleFFN(input_size=X.shape[1], n_classes=len(np.unique(dataset.labels)), dropout=0.4)
        model.load_state_dict(ck['model_state'])
        model.to(device)
        model.eval()
        all_probs = []
        with torch.no_grad():
            for xb, yb in full_loader:
                xb = xb.to(device)
                logits = model(xb)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                all_probs.append(probs)
        all_probs = np.concatenate(all_probs, axis=0)
        if probs_sum is None:
            probs_sum = all_probs
        else:
            probs_sum += all_probs

    probs_avg = probs_sum / len(model_paths)
    preds = np.argmax(probs_avg, axis=1)
    labels = dataset.labels
    acc = (preds == labels).mean()

    cm = confusion_matrix(labels, preds)
    print(f'Ensemble accuracy on full dataset: {acc:.4f} ({acc*100:.2f}%)')
    print('\nConfusion matrix:')
    print(cm)
    print('\nClassification report:')
    print(classification_report(labels, preds, target_names=['Digit','Char','Image']))

    # save ensemble outputs
    np.save(run_dir / 'ensemble_preds.npy', preds)
    np.save(run_dir / 'ensemble_probs.npy', probs_avg)

    # save confusion matrix figure
    fig, ax = plt.subplots(figsize=(7,6))
    im = ax.imshow(cm, cmap='Blues', aspect='auto')
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(['Digit','Char','Image'])
    ax.set_yticklabels(['Digit','Char','Image'])
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'Ensemble Confusion Matrix ({acc*100:.2f}%)')
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i,j]), ha='center', va='center', color='black')
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(run_dir / 'ensemble_confusion_matrix.png', dpi=150)
    plt.close()

    # save summary
    summary = {
        'ensemble_acc': float(acc),
        'n_models': len(model_paths),
        'model_paths': [str(p) for p in model_paths]
    }
    with open(run_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"Run complete. Outputs saved to: {run_dir}")

if __name__ == '__main__':
    main()
