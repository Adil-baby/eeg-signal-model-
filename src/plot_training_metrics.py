import json
import argparse
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt


def plot_metrics(data_dir, feature_type='bandpower'):
    # Try to find the appropriate metrics file
    if feature_type == 'bandpower':
        metrics_path = Path(data_dir) / 'checkpoints' / 'metrics_bandpower.json'
    elif feature_type == 'raw':
        metrics_path = Path(data_dir) / 'checkpoints' / 'metrics_raw.json'
    else:
        metrics_path = Path(data_dir) / 'checkpoints' / 'metrics.json'
    
    # Fallback to metrics_bandpower if default doesn't exist
    if not metrics_path.exists():
        metrics_path = Path(data_dir) / 'checkpoints' / 'metrics_bandpower.json'
    
    if not metrics_path.exists():
        print(f'Metrics file not found: {metrics_path}')
        return
    
    # Detect feature type from filename
    feature_type = 'bandpower' if 'bandpower' in str(metrics_path) else 'raw'
    
    with open(metrics_path) as f:
        metrics = json.load(f)
    
    epochs = [m['epoch'] for m in metrics]
    train_loss = [m['train_loss'] for m in metrics]
    val_loss = [m['val_loss'] for m in metrics]
    train_acc = [m['train_acc'] for m in metrics]
    val_acc = [m['val_acc'] for m in metrics]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.plot(epochs, train_loss, 'o-', label='Train Loss', linewidth=2, markersize=4)
    ax1.plot(epochs, val_loss, 's-', label='Val Loss', linewidth=2, markersize=4)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training vs Validation Loss', fontsize=14)
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3)
    
    ax2.plot(epochs, train_acc, 'o-', label='Train Acc', linewidth=2, markersize=4)
    ax2.plot(epochs, val_acc, 's-', label='Val Acc', linewidth=2, markersize=4)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Training vs Validation Accuracy', fontsize=14)
    ax2.legend(fontsize=11)
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    fig.suptitle(f'Training Metrics - {feature_type.upper()} Features', fontsize=16, y=1.00)
    
    # Timestamped filename
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    out_path = Path(data_dir) / 'checkpoints' / f'training_metrics_{feature_type}_{timestamp}.png'
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'Plot saved: {out_path}')
    plt.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True)
    p.add_argument('--feature-type', choices=['raw', 'bandpower'], default='bandpower')
    args = p.parse_args()
    plot_metrics(args.data_dir, feature_type=args.feature_type)
