import os
import argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import csv


def plot_eeg_samples(data_dir, labels_csv, n_samples_per_class=3):
    """Plot sample EEG signals for each class."""
    # read labels csv
    entries = {}  # class_id -> list of (path, label)
    csv_path = os.path.join(data_dir, labels_csv)
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rel_path = row['file']
            label = int(row['label'])
            full_path = os.path.join(data_dir, rel_path)
            if label not in entries:
                entries[label] = []
            entries[label].append(full_path)
    
    class_names = ['Digit', 'Char', 'Image']
    
    # plot samples per class
    for class_id in sorted(entries.keys()):
        if class_id >= len(class_names):
            class_name = f'Class{class_id}'
        else:
            class_name = class_names[class_id]
        
        paths = entries[class_id][:n_samples_per_class]
        n = len(paths)
        
        fig, axes = plt.subplots(n, 1, figsize=(14, 4 * n))
        if n == 1:
            axes = [axes]
        
        for idx, path in enumerate(paths):
            try:
                import mne
                raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
                signal = raw.get_data()
                sfreq = raw.info.get('sfreq', 250.0)
            except Exception as e:
                print(f'Error loading {path}: {e}')
                continue
            
            # plot first 3 channels
            n_ch = min(3, signal.shape[0])
            t = np.arange(signal.shape[1]) / sfreq
            
            ax = axes[idx]
            for ch in range(n_ch):
                ax.plot(t, signal[ch, :], label=f'Ch {ch}', alpha=0.8, linewidth=1)
            ax.set_xlabel('Time (s)', fontsize=10)
            ax.set_ylabel('Amplitude (µV)', fontsize=10)
            ax.set_title(f'{class_name} - Sample {idx+1} ({signal.shape[0]} channels, {signal.shape[1]} samples)', fontsize=11)
            ax.legend(fontsize=9, loc='upper right')
            ax.grid(alpha=0.3)
        
        plt.tight_layout()
        # Timestamped filename
        timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        out_path = os.path.join(data_dir, 'checkpoints', f'eeg_samples_{class_name.lower()}_{timestamp}.png')
        plt.savefig(out_path, dpi=100, bbox_inches='tight')
        print(f'Sample plot saved: {out_path}')
        plt.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True)
    p.add_argument('--labels-csv', default='labels.csv')
    p.add_argument('--n-samples', type=int, default=3)
    args = p.parse_args()
    
    os.makedirs(os.path.join(args.data_dir, 'checkpoints'), exist_ok=True)
    plot_eeg_samples(args.data_dir, args.labels_csv, n_samples_per_class=args.n_samples)
