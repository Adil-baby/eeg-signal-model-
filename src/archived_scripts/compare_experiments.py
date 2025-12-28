import os
import json
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def compare_experiments(data_dir):
    """Compare bandpower vs raw EEG experiments side-by-side."""
    ckpt_dir = Path(data_dir) / 'checkpoints'
    
    # Load metrics
    bandpower_metrics_path = ckpt_dir / 'metrics_bandpower.json'
    raw_metrics_path = ckpt_dir / 'metrics_raw.json'
    
    results = {}
    for name, path in [('Bandpower', bandpower_metrics_path), ('Raw EEG', raw_metrics_path)]:
        if path.exists():
            with open(path) as f:
                metrics = json.load(f)
            best_epoch = max(metrics, key=lambda m: m['val_acc'])
            results[name] = best_epoch
            print(f"\n{'='*60}")
            print(f"  {name.upper()}")
            print(f"{'='*60}")
            print(f"  Best Epoch: {best_epoch['epoch']}")
            print(f"  Train Acc:  {best_epoch['train_acc']:.4f} ({best_epoch['train_acc']*100:.2f}%)")
            print(f"  Val Acc:    {best_epoch['val_acc']:.4f} ({best_epoch['val_acc']*100:.2f}%)")
            print(f"  Train Loss: {best_epoch['train_loss']:.4f}")
            print(f"  Val Loss:   {best_epoch['val_loss']:.4f}")
            print(f"  LR:         {best_epoch['lr']:.6f}")
    
    # Compare
    if len(results) == 2:
        bandpower_acc = results['Bandpower']['val_acc']
        raw_acc = results['Raw EEG']['val_acc']
        winner = 'Bandpower' if bandpower_acc > raw_acc else 'Raw EEG'
        margin = abs(bandpower_acc - raw_acc)
        
        print(f"\n{'='*60}")
        print(f"  WINNER: {winner} (+{margin*100:.2f}% better)")
        print(f"{'='*60}\n")
        
        # Plot comparison
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Get full metrics for plotting
        if bandpower_metrics_path.exists():
            with open(bandpower_metrics_path) as f:
                bp_metrics = json.load(f)
            bp_epochs = [m['epoch'] for m in bp_metrics]
            bp_val_acc = [m['val_acc'] for m in bp_metrics]
            axes[0].plot(bp_epochs, bp_val_acc, 'o-', label='Bandpower', linewidth=2, markersize=4, color='blue')
        
        if raw_metrics_path.exists():
            with open(raw_metrics_path) as f:
                raw_metrics_json = json.load(f)
            raw_epochs = [m['epoch'] for m in raw_metrics_json]
            raw_val_acc = [m['val_acc'] for m in raw_metrics_json]
            axes[0].plot(raw_epochs, raw_val_acc, 's-', label='Raw EEG', linewidth=2, markersize=4, color='green')
        
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Validation Accuracy', fontsize=12)
        axes[0].set_title('Bandpower vs Raw EEG Comparison', fontsize=14)
        axes[0].legend(fontsize=11)
        axes[0].grid(alpha=0.3)
        
        # Bar chart of best accuracies
        methods = list(results.keys())
        accs = [results[m]['val_acc'] for m in methods]
        colors = ['blue', 'green']
        bars = axes[1].bar(methods, accs, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
        axes[1].set_ylabel('Best Validation Accuracy', fontsize=12)
        axes[1].set_title('Best Model Accuracy Comparison', fontsize=14)
        axes[1].set_ylim([0, 1])
        axes[1].grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, acc in zip(bars, accs):
            height = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width()/2., height,
                        f'{acc*100:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        out_path = ckpt_dir / 'comparison.png'
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        print(f'Comparison plot saved: {out_path}')
        
        # Print recommendation
        print(f"\n{'='*60}")
        print(f"  RECOMMENDATION")
        print(f"{'='*60}")
        print(f"  Use {winner} checkpoint: {winner.lower().replace(' ', '_')}.pth")
        print(f"  Validation Accuracy: {max(bandpower_acc, raw_acc)*100:.2f}%")
        print(f"{'='*60}\n")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True)
    args = p.parse_args()
    compare_experiments(args.data_dir)
