import os
import argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import DataLoader, Dataset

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
        features = extract_eeg_features(sig, sfreq=self.sfreq, feature_type='bandpower')
        return features, label


def detect_feature_type(ckpt_path):
    """Detect feature type from checkpoint path."""
    ckpt_path_str = str(ckpt_path).lower()
    if 'bandpower' in ckpt_path_str:
        return 'bandpower'
    elif 'raw' in ckpt_path_str:
        return 'raw'
    return None


def try_load_checkpoint(ckpt_path, model, device, strict=True):
    """
    Attempt to load checkpoint with fallback for architecture mismatch.
    
    Returns True if successful, False otherwise.
    """
    try:
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt['model_state'], strict=strict)
        return True
    except RuntimeError as e:
        if 'size mismatch' in str(e) or 'missing key' in str(e) or 'unexpected key' in str(e):
            if strict:
                print(f"Warning: Architecture mismatch detected. Attempting non-strict load...")
                try:
                    ckpt = torch.load(ckpt_path, map_location=device)
                    model.load_state_dict(ckpt['model_state'], strict=False)
                    print("Non-strict load successful (some weights may be uninitialized)")
                    return True
                except Exception as e2:
                    print(f"Non-strict load also failed: {e2}")
                    return False
            return False
        raise


def evaluate(data_dir, labels_csv, ckpt_path, num_classes, feature_type='raw', device='cpu'):
    dataset = EEGDataset(data_dir, labels_csv, sfreq=250.0)
    
    # Auto-detect feature type from checkpoint path if not explicitly provided
    detected_feature_type = detect_feature_type(ckpt_path)
    if detected_feature_type and feature_type == 'raw':
        feature_type = detected_feature_type
        print(f"Auto-detected feature type: {feature_type}")
    
    if feature_type == 'bandpower':
        bp_dataset = BandpowerDataset(dataset, sfreq=250.0)
        loader = DataLoader(bp_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn_bandpower)
        sample_feat, _ = bp_dataset[0]
        input_size = sample_feat.shape[0]
        model = SimpleFFN(input_size=input_size, n_classes=num_classes, dropout=0.3)
        print(f"Created SimpleFFN model (input_size={input_size})")
    else:
        loader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)
        sample_sig, _ = dataset[0]
        n_channels = sample_sig.shape[0]
        model = CNNLSTM(n_channels=n_channels, n_classes=num_classes, dropout=0.6)
        print(f"Created CNNLSTM model (n_channels={n_channels})")
    
    # Load checkpoint
    success = try_load_checkpoint(ckpt_path, model, device, strict=True)
    if not success:
        print(f"ERROR: Could not load checkpoint from {ckpt_path}")
        print(f"Model expects a {feature_type} model, but checkpoint may be from different architecture.")
        return
    
    model.to(device)
    model.eval()
    
    all_preds = []
    all_labels = []
    
    print('Evaluating on full dataset...')
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(x_batch)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    cm = confusion_matrix(all_labels, all_preds)
    print('\nConfusion Matrix:')
    print(cm)
    
    class_names = ['Digit', 'Char', 'Image'][:num_classes]
    print('\nClassification Report:')
    print(classification_report(all_labels, all_preds, target_names=class_names))
    
    # Calculate overall accuracy
    overall_acc = np.sum(np.diag(cm)) / np.sum(cm)
    print(f'\nOverall Accuracy: {overall_acc:.4f}')
    
    # plot confusion matrix
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap='Blues', aspect='auto')
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(class_names, fontsize=11)
    ax.set_yticklabels(class_names, fontsize=11)
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('True', fontsize=12)
    ax.set_title(f'Confusion Matrix - {feature_type.upper()} ({overall_acc:.2%})', fontsize=14)
    
    for i in range(num_classes):
        for j in range(num_classes):
            # use black text for better contrast against light backgrounds
            ax.text(j, i, str(cm[i, j]), ha='center', va='center', color='black', fontsize=12)
    
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    
    # Timestamped filename
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    out_path = Path(data_dir) / 'checkpoints' / f'confusion_matrix_{feature_type}_{timestamp}.png'
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'\nConfusion matrix plot saved: {out_path}')
    plt.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True)
    p.add_argument('--labels-csv', default='labels.csv')
    p.add_argument('--ckpt', default=None)
    p.add_argument('--num-classes', type=int, default=3)
    p.add_argument('--feature-type', choices=['raw', 'bandpower'], default=None)
    p.add_argument('--device', default=None)
    args = p.parse_args()
    
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Try to find best checkpoint if not specified
    ckpt_dir = Path(args.data_dir) / 'checkpoints'
    primary_run = ckpt_dir / 'run_2025-12-24_09-12-36_high_effort' / 'all models'
    if args.ckpt:
        ckpt_path = args.ckpt
    else:
        # Prefer the canonical high-effort run's model_4 (best single), otherwise pick any model or fall back to legacy files
        if primary_run.exists():
            preferred = primary_run / 'model_4_best.pth'
            if preferred.exists():
                ckpt_path = str(preferred)
                print(f"Using primary run checkpoint: {ckpt_path}")
            else:
                # pick the first model_*_best.pth in the folder
                candidates = sorted(primary_run.glob('model_*_best.pth'))
                if candidates:
                    ckpt_path = str(candidates[0])
                    print(f"Using primary run checkpoint: {ckpt_path}")
                else:
                    print(f"Primary run found but no model_*_best.pth files present in {primary_run}")
                    ckpt_path = None
        else:
            ckpt_path = None

        if ckpt_path is None:
            # Legacy fallbacks in checkpoints root or archives
            bandpower_ckpt = ckpt_dir / 'best_bandpower.pth'
            raw_ckpt = ckpt_dir / 'best_raw.pth'
            generic_ckpt = ckpt_dir / 'best.pth'
            archives_dir = ckpt_dir / 'archives'

            if bandpower_ckpt.exists():
                ckpt_path = str(bandpower_ckpt)
                print(f"Using bandpower checkpoint: {ckpt_path}")
            elif raw_ckpt.exists():
                ckpt_path = str(raw_ckpt)
                print(f"Using raw EEG checkpoint: {ckpt_path}")
            elif generic_ckpt.exists():
                ckpt_path = str(generic_ckpt)
                print(f"Using generic checkpoint: {ckpt_path}")
            else:
                # search archives for any model file
                if archives_dir.exists():
                    arch_candidates = sorted(archives_dir.rglob('*.pth'))
                    if arch_candidates:
                        ckpt_path = str(arch_candidates[0])
                        print(f"Using archived checkpoint: {ckpt_path}")
                if ckpt_path is None:
                    print(f"ERROR: No checkpoint found in {ckpt_dir} or archives")
                    exit(1)
    
    # Auto-detect feature type if not specified
    if args.feature_type is None:
        args.feature_type = detect_feature_type(ckpt_path) or 'raw'
    
    evaluate(args.data_dir, args.labels_csv, ckpt_path, args.num_classes, 
             feature_type=args.feature_type, device=device)
