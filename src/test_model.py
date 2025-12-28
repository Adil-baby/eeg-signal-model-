import argparse
from pathlib import Path
import numpy as np
import torch

try:
    from src.train_high_effort import InMemoryBandpowerDataset
    from src.model import SimpleFFN
except Exception:
    from train_high_effort import InMemoryBandpowerDataset
    from model import SimpleFFN


def test_ensemble(data_dir, run_dir, sample_idx=None, device=None):
    """Test ensemble or best model on a sample."""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    
    run_path = Path(data_dir) / 'checkpoints' / run_dir
    if not run_path.exists():
        print(f'Run folder not found: {run_path}')
        return
    
    # Load dataset
    print('Loading bandpower dataset...')
    ds = InMemoryBandpowerDataset(data_dir, 'labels.csv')
    X = torch.tensor(ds.features, dtype=torch.float32)
    y = ds.labels
    class_names = ['Digit', 'Char', 'Image']
    
    # pick a sample
    if sample_idx is None:
        sample_idx = np.random.randint(0, len(ds))
    print(f'\nTesting on sample {sample_idx} (True class: {class_names[y[sample_idx]]})')
    
    x_sample = X[sample_idx:sample_idx+1].to(device)
    
    # Test ensemble
    print('\n=== ENSEMBLE PREDICTION ===')
    # Look for models in 'all models' subfolder or directly in run folder
    model_files = sorted(run_path.glob('all models/model_*_best.pth'))
    if not model_files:
        model_files = sorted(run_path.glob('model_*_best.pth'))
    print(f'Found {len(model_files)} models')
    probs_sum = None
    
    for mf in model_files:
        ck = torch.load(str(mf), map_location=device)
        model = SimpleFFN(input_size=X.shape[1], n_classes=3, dropout=0.4)
        try:
            model.load_state_dict(ck['model_state'])
        except Exception as e:
            print(f'Error loading {mf.name}: {e}')
            continue
        model.to(device)
        model.eval()
        
        with torch.no_grad():
            logits = model(x_sample)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        
        if probs_sum is None:
            probs_sum = probs
        else:
            probs_sum += probs
    
    if probs_sum is None:
        print('ERROR: Could not load any models')
        return
    
    probs_avg = probs_sum / len(model_files)
    pred_ens = np.argmax(probs_avg[0])
    
    print(f'Ensemble prediction: {class_names[pred_ens]}')
    print(f'Confidence scores:')
    for i, cls in enumerate(class_names):
        print(f'  {cls}: {probs_avg[0, i]:.4f} ({probs_avg[0, i]*100:.2f}%)')
    
    # Test best single model
    print('\n=== BEST SINGLE MODEL PREDICTION ===')
    best_models = sorted(run_path.glob('all models/model_*_best.pth'))
    if not best_models:
        best_models = sorted(run_path.glob('model_*_best.pth'))
        # Find which is best by loading and testing
        best_acc = 0.0
        best_mf = None
        best_preds = None
        
        for mf in best_models:
            ck = torch.load(str(mf), map_location=device)
            model = SimpleFFN(input_size=X.shape[1], n_classes=3, dropout=0.4)
            model.load_state_dict(ck['model_state'])
            model.to(device)
            model.eval()
            
            with torch.no_grad():
                logits = model(x_sample)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                pred = np.argmax(probs[0])
            
            # we already know from earlier runs, but let's show the best
            if mf.stem in ['model_4_best', 'model_5_best']:  # Known best models
                print(f'{mf.stem}: {class_names[pred]}')
                print(f'  Confidence scores:')
                for i, cls in enumerate(class_names):
                    print(f'    {cls}: {probs[0, i]:.4f} ({probs[0, i]*100:.2f}%)')
                break
    
    # Ground truth
    print(f'\n=== GROUND TRUTH ===')
    print(f'True class: {class_names[y[sample_idx]]}')
    print(f'Ensemble correct: {pred_ens == y[sample_idx]} ✓' if pred_ens == y[sample_idx] else f'Ensemble correct: {pred_ens == y[sample_idx]} ✗')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', default='data')
    p.add_argument('--run-dir', default='run_2025-12-24_09-12-36_high_effort')
    p.add_argument('--sample-idx', type=int, default=None, help='Sample index to test (default: random)')
    p.add_argument('--device', default=None)
    args = p.parse_args()
    
    test_ensemble(args.data_dir, args.run_dir, sample_idx=args.sample_idx, device=args.device)
