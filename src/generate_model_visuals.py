import os
import argparse
from pathlib import Path
from datetime import datetime
import shutil

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

import torch

try:
    from src.train_high_effort import InMemoryBandpowerDataset
    from src.model import SimpleFFN
except Exception:
    from train_high_effort import InMemoryBandpowerDataset
    from model import SimpleFFN


def save_confusion(cm, labels, out_path, classes=['Digit','Char','Image']):
    fig, ax = plt.subplots(figsize=(6,5))
    im = ax.imshow(cm, cmap='Blues', aspect='auto')
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'Confusion Matrix')
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i,j]), ha='center', va='center', color='black')
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True)
    p.add_argument('--run-dir', required=True, help='run folder inside data/checkpoints')
    p.add_argument('--device', default=None)
    args = p.parse_args()

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)

    run_path = Path(args.data_dir) / 'checkpoints' / args.run_dir
    if not run_path.exists():
        print('Run folder not found:', run_path)
        return

    visuals_dir = run_path / 'visuals'
    visuals_dir.mkdir(exist_ok=True)

    # prepare dataset
    print('Building bandpower dataset...')
    ds = InMemoryBandpowerDataset(args.data_dir, 'labels.csv')
    X = torch.tensor(ds.features, dtype=torch.float32)
    y = ds.labels
    full_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X, torch.tensor(y)), batch_size=64)

    # copy general EEG sample images if present in data/checkpoints run folders
    # prefer corrected run folder if exists
    cp_candidates = list(Path(args.data_dir).glob('checkpoints/run_*_corrected/**/eeg_samples_*_*.png'))
    # also search root checkpoints
    cp_candidates += list((Path(args.data_dir) / 'checkpoints').glob('eeg_samples_*_*.png'))
    copied = set()
    for pth in cp_candidates:
        dest = visuals_dir / pth.name
        try:
            shutil.copy(pth, dest)
            copied.add(pth.name)
        except Exception:
            pass
    if copied:
        print('Copied EEG sample images:', copied)

    # find model files
    model_files = sorted(run_path.glob('model_*_best.pth'))
    if not model_files:
        print('No model_?_best.pth files found in run folder')
        return

    # evaluate all models to find best
    best_acc = 0.0
    best_model_name = None
    model_accs = {}
    
    for mf in model_files:
        name = mf.stem
        ck = torch.load(str(mf), map_location=device)
        model = SimpleFFN(input_size=X.shape[1], n_classes=3, dropout=0.4)
        try:
            model.load_state_dict(ck['model_state'])
        except Exception as e:
            print('Error loading state_dict for', name, ':', e)
            continue
        model.to(device)
        model.eval()
        preds = []
        labels_all = []
        with torch.no_grad():
            for xb, yb in full_loader:
                xb = xb.to(device)
                logits = model(xb)
                p = torch.argmax(logits, dim=1).cpu().numpy()
                preds.append(p)
                labels_all.append(yb.numpy())
        preds = np.concatenate(preds)
        labels_all = np.concatenate(labels_all)
        acc = (preds == labels_all).mean()
        model_accs[name] = acc
        print(f'{name}: accuracy = {acc:.4f}')
        
        if acc > best_acc:
            best_acc = acc
            best_model_name = name

    # save only best model visuals
    if best_model_name:
        print(f'\nBest model: {best_model_name} ({best_acc:.4f})')
        mf = run_path / f'{best_model_name}.pth'
        ck = torch.load(str(mf), map_location=device)
        model = SimpleFFN(input_size=X.shape[1], n_classes=3, dropout=0.4)
        model.load_state_dict(ck['model_state'])
        model.to(device)
        model.eval()
        preds = []
        labels_all = []
        with torch.no_grad():
            for xb, yb in full_loader:
                xb = xb.to(device)
                logits = model(xb)
                p = torch.argmax(logits, dim=1).cpu().numpy()
                preds.append(p)
                labels_all.append(yb.numpy())
        preds = np.concatenate(preds)
        labels_all = np.concatenate(labels_all)
        cm = confusion_matrix(labels_all, preds)
        
        # save best confusion
        out_cm = visuals_dir / f'BEST_MODEL_confusion.png'
        save_confusion(cm, labels_all, out_cm)
        
        # copy best training plot if exists
        tplot = run_path / f'{best_model_name}_training_plot.png'
        if tplot.exists():
            shutil.copy(tplot, visuals_dir / f'BEST_MODEL_training_plot.png')
        
        # save best classification report
        report = classification_report(labels_all, preds, target_names=['Digit','Char','Image'])
        with open(visuals_dir / f'BEST_MODEL_report.txt', 'w') as f:
            f.write(report)
    
    # also copy ensemble confusion if exists
    ens_cm = run_path / 'ensemble_confusion_matrix.png'
    if ens_cm.exists():
        shutil.copy(ens_cm, visuals_dir / 'ENSEMBLE_confusion_matrix.png')

    print(f'\nAll done. Best model visuals saved to {visuals_dir}')

if __name__ == '__main__':
    main()
