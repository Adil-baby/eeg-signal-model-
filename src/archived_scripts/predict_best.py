import os
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from data_loader import EEGDataset
from model import CNNLSTM, SimpleFFN
from features import extract_eeg_features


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
    features, labels = zip(*batch)
    features = np.array(features, dtype=np.float32)
    labels = np.array(labels, dtype=np.int64)
    return torch.from_numpy(features), torch.tensor(labels, dtype=torch.long)


class BandpowerDataset:
    def __init__(self, eeg_dataset, sfreq=250.0):
        self.eeg_dataset = eeg_dataset
        self.sfreq = sfreq
    
    def __len__(self):
        return len(self.eeg_dataset)
    
    def __getitem__(self, idx):
        sig, label = self.eeg_dataset[idx]
        features = extract_eeg_features(sig, sfreq=self.sfreq, feature_type='bandpower')
        return features, label


def predict_best_model(data_dir, labels_csv, feature_type='raw', device='cpu'):
    """Load best model and make predictions on full dataset."""
    ckpt_dir = Path(data_dir) / 'checkpoints'
    ckpt_path = ckpt_dir / f'best_{feature_type}.pth'
    
    if not ckpt_path.exists():
        print(f'Checkpoint not found: {ckpt_path}')
        return
    
    print(f'Loading best {feature_type} model from {ckpt_path}...')
    
    # Load dataset
    eeg_dataset = EEGDataset(data_dir, labels_csv, sfreq=250.0)
    
    if feature_type == 'bandpower':
        ds = BandpowerDataset(eeg_dataset, sfreq=250.0)
        collate = collate_fn_bandpower
        sample_feat, _ = ds[0]
        input_size = sample_feat.shape[0]
        model = SimpleFFN(input_size=input_size, n_classes=3, dropout=0.3)
    else:
        ds = eeg_dataset
        collate = collate_fn
        sample_sig, _ = eeg_dataset[0]
        n_channels = sample_sig.shape[0]
        model = CNNLSTM(n_channels=n_channels, n_classes=3, dropout=0.6)
    
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate)
    
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    model.to(device)
    model.eval()
    
    all_preds = []
    all_probs = []
    all_labels = []
    
    print(f'Making predictions on {len(ds)} samples...')
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(x_batch)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    
    # Accuracy
    acc = (all_preds == all_labels).mean()
    
    print(f'\nOverall Accuracy: {acc*100:.2f}%')
    
    # Per-class accuracy
    class_names = ['Digit', 'Char', 'Image']
    for cls_id in range(3):
        mask = all_labels == cls_id
        if mask.sum() > 0:
            cls_acc = (all_preds[mask] == all_labels[mask]).mean()
            print(f'{class_names[cls_id]:10s}: {cls_acc*100:.2f}% ({mask.sum()} samples)')
    
    # Top predictions
    print(f'\nTop predictions (first 20 samples):')
    for i in range(min(20, len(all_labels))):
        true_class = class_names[all_labels[i]]
        pred_class = class_names[all_preds[i]]
        confidence = all_probs[i][all_preds[i]]
        status = '✓' if all_preds[i] == all_labels[i] else '✗'
        print(f'{status} Sample {i:3d}: True={true_class:6s}, Pred={pred_class:6s}, Conf={confidence:.2%}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True)
    p.add_argument('--labels-csv', default='labels.csv')
    p.add_argument('--feature-type', choices=['raw', 'bandpower'], default='raw')
    p.add_argument('--device', default=None)
    args = p.parse_args()
    
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    predict_best_model(args.data_dir, args.labels_csv, args.feature_type, device=device)
