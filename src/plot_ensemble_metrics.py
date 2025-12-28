import json
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

try:
    from src.train_high_effort import InMemoryBandpowerDataset
    from src.model import SimpleFFN
except Exception:
    from train_high_effort import InMemoryBandpowerDataset
    from model import SimpleFFN


def load_dataset(data_dir, labels_csv='labels.csv'):
    ds = InMemoryBandpowerDataset(data_dir, labels_csv)
    X = torch.tensor(ds.features, dtype=torch.float32)
    y = ds.labels
    return X, y


def evaluate_model_on_full(model_path, X, y, device='cpu'):
    ck = torch.load(model_path, map_location=device)
    input_size = X.shape[1]
    model = SimpleFFN(input_size=input_size, n_classes=len(np.unique(y)), dropout=0.4)
    model.load_state_dict(ck['model_state'])
    model.to(device)
    model.eval()
    with torch.no_grad():
        logits = model(X.to(device))
        preds = torch.argmax(logits, dim=1).cpu().numpy()
    acc = (preds == y).mean()
    return acc


def main():
    run_dir = Path('data') / 'checkpoints' / 'run_2025-12-24_09-12-36_high_effort'
    all_models_dir = run_dir / 'all models'
    visuals_dir = run_dir / 'visuals'
    visuals_dir.mkdir(parents=True, exist_ok=True)

    # load summary.json (ensemble acc)
    summary_path = run_dir / 'summary.json'
    ensemble_acc = None
    if summary_path.exists():
        with open(summary_path, 'r') as f:
            summary = json.load(f)
            ensemble_acc = float(summary.get('ensemble_acc', 0.0))

    # load dataset
    X, y = load_dataset('data', 'labels.csv')

    # find model files
    model_files = sorted(all_models_dir.glob('model_*_best.pth'))
    model_accs = []
    labels = []
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    for p in model_files:
        acc = evaluate_model_on_full(p, X, y, device=device)
        model_accs.append(acc)
        labels.append(p.stem)

    # plot
    plt.figure(figsize=(8,5))
    xs = np.arange(len(model_accs))
    plt.bar(xs, np.array(model_accs)*100, color='tab:blue')
    plt.xticks(xs, labels, rotation=45)
    plt.ylim(0, 100)
    plt.ylabel('Accuracy (%)')
    plt.title('Per-Model Accuracy on Full Dataset (High-Effort Run)')

    if ensemble_acc is not None:
        plt.axhline(ensemble_acc*100, color='tab:red', linestyle='--', label=f'Ensemble: {ensemble_acc*100:.2f}%')
        plt.legend()

    out_path = visuals_dir / 'ensemble_training_metrics.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f'Saved ensemble training metrics plot: {out_path}')


if __name__ == '__main__':
    main()
