# EEG Classification - Usage Guide

## Quick Start

### Evaluate the Best Model (Bandpower)
```bash
python src/evaluate.py --data-dir data --ckpt data/checkpoints/run_2025-12-24_09-12-36_high_effort/all\ models/model_4_best.pth --feature-type bandpower
```

This will:
- Load the pre-trained bandpower model
- Compute confusion matrix on the full dataset
- Print classification report with per-class metrics
- Save confusion matrix visualization with timestamp: `confusion_matrix_bandpower_YYYY-MM-DD_HH-MM-SS.png`

### Generate Training Visualizations
```bash
python src/plot_training_metrics.py --data-dir data
python src/plot_eeg_samples.py --data-dir data
```

Both automatically save files with timestamps for easy organization.

---

## Model Checkpoints

### Available Pre-trained Models

| Model | File | Accuracy | Feature Type |
|-------|------|----------|--------------|
| **Primary Run** | `data/checkpoints/run_2025-12-24_09-12-36_high_effort/` | **98.12% (ensemble)** | Bandpower (ensemble: see `all models/`)
| Raw EEG (legacy) | `data/checkpoints/archives/` | 38.41% | Raw EEG (legacy checkpoints may be in archives/) |

### Loading a Checkpoint in Python

```python
import torch
from src.model import SimpleFFN
from src.features import extract_eeg_features

# Load model
model = SimpleFFN(input_size=195, n_classes=3, dropout=0.3)
checkpoint = torch.load('data/checkpoints/run_2025-12-24_09-12-36_high_effort/all models/model_4_best.pth', map_location='cpu')
model.load_state_dict(checkpoint['model_state'])
model.eval()

# Make predictions
with torch.no_grad():
    # features: shape (batch_size, 195)
    output = model(features)
    predictions = torch.argmax(output, dim=1)
```

---

## Training a New Model

### Using Bandpower Features (Recommended)
```bash
python src/train_optimized.py \
    --data-dir data \
    --labels-csv labels.csv \
    --feature-type bandpower \
    --batch-size 64 \
    --epochs 100 \
    --device cuda
```

### Using Raw EEG Signals
```bash
python src/train_optimized.py \
    --data-dir data \
    --labels-csv labels.csv \
    --feature-type raw \
    --batch-size 16 \
    --epochs 200 \
    --device cuda
```

### Command-Line Arguments

```
--data-dir DATA_DIR           Path to data directory (default: data)
--labels-csv LABELS_CSV       Path to labels CSV file (default: labels.csv)
--feature-type {raw,bandpower} Feature type to use (default: raw)
--batch-size BATCH_SIZE       Batch size (default: 32)
--epochs EPOCHS               Number of epochs (default: 100)
--lr LEARNING_RATE            Learning rate (default: 0.001)
--dropout DROPOUT             Dropout rate (default: 0.3)
--device {cuda,cpu}           Device to use (default: cuda if available)
--output-dir OUTPUT_DIR       Output directory (default: checkpoints)
```

---

## Output Files

All training outputs are automatically saved in `data/checkpoints/` with the following structure:

### Checkpoints & Metrics (updated)

- **Primary run (recommended):** `data/checkpoints/run_2025-12-24_09-12-36_high_effort/`
    - `all models/` - trained models: `model_*_best.pth` and per-model plots
    - `visuals/` - ensemble/confusion matrices and EEG sample plots

- **Legacy files:** older single-file checkpoints and metrics (if present) were moved to `data/checkpoints/archives/` during cleanup. Scripts still support loading from those legacy locations for compatibility.

### Visualizations (with timestamps)
- `training_metrics_YYYY-MM-DD_HH-MM-SS.png` - Loss/accuracy curves
- `confusion_matrix_{feature_type}_YYYY-MM-DD_HH-MM-SS.png` - Confusion matrix
- `eeg_samples_{digit|char|image}_YYYY-MM-DD_HH-MM-SS.png` - Sample EEG traces

---

## Data Format

### Required Directory Structure
```
data/
├── labels.csv              # File-to-class mapping
├── Digit/                  # Digit class EDF files
│   ├── sample1.edf
│   ├── sample2.edf
│   └── ...
├── Char/                   # Char class EDF files
│   ├── sample1.edf
│   ├── sample2.edf
│   └── ...
└── Image/                  # Image class EDF files
    ├── sample1.edf
    ├── sample2.edf
    └── ...
```

### Labels CSV Format
```csv
file,label
Digit/sample1.edf,0
Digit/sample2.edf,0
Char/sample1.edf,1
Char/sample2.edf,1
Image/sample1.edf,2
Image/sample2.edf,2
...
```

---

## Feature Types Explained

### Bandpower (Recommended ⭐)
- **Description:** Power spectral density computed via Welch's method across 5 EEG bands
- **Bands:** Delta (1-4 Hz), Theta (4-8 Hz), Alpha (8-13 Hz), Beta (13-30 Hz), Gamma (30-40 Hz)
- **Input Size:** 39 channels × 5 bands = 195 features
- **Accuracy:** 88.12%
- **Speed:** Fast (simple features)
- **Best For:** Quick, reliable classifications

### Raw EEG
- **Description:** Uncompressed EEG time series
- **Input Size:** 39 channels × 1536 timepoints = 59,904 features
- **Accuracy:** 38.41% (not recommended)
- **Speed:** Slow (large feature space)
- **Best For:** Experimental research

---

## Performance Metrics Explained

### Confusion Matrix
Shows how predictions align with ground truth:
```
                Predicted
           Digit Char Image
True Digit  191   17   22
     Char    14  210    6
    Image    10   13  207
```

- **Diagonal values:** Correct predictions
- **Off-diagonal values:** Misclassifications

### Classification Report
```
              precision    recall  f1-score   support
       Digit       0.89      0.83      0.86       230
        Char       0.88      0.91      0.89       230
       Image       0.88      0.90      0.89       230
    
    accuracy                           0.88       690
   macro avg       0.88      0.88      0.88       690
weighted avg       0.88      0.88      0.88       690
```

- **Precision:** Of predicted positives, how many are correct?
- **Recall:** Of actual positives, how many did we find?
- **F1-Score:** Harmonic mean of precision and recall
- **Support:** Number of samples in each class

---

## Troubleshooting

### CUDA Not Available
```bash
# Run on CPU instead
python src/evaluate.py --data-dir data --device cpu
```

### Out of Memory
```bash
# Reduce batch size
python src/train_optimized.py --batch-size 8 --device cuda
```

### Module Not Found Errors
```bash
# Install dependencies
pip install -r requirements.txt
```

### Checkpoint Loading Errors
The updated `evaluate.py` automatically:
- Detects feature type from checkpoint filename
- Uses non-strict loading as fallback
- Reports which weights are uninitialized

---

## Architecture Details

### SimpleFFN (Bandpower Model)
```
Input (195 features)
    ↓
Dense (195 → 256) + ReLU + BatchNorm
    ↓
Dropout (0.3)
    ↓
Dense (256 → 128) + ReLU + BatchNorm
    ↓
Dropout (0.3)
    ↓
Dense (128 → 3) + Softmax
    ↓
Output (3 classes)
```

### CNNLSTM (Raw EEG Model)
```
Input (39 channels × 1536 timepoints)
    ↓
Conv1D (39 → 64 channels, kernel 5) + ReLU
    ↓
LSTM (64 → 128 units)
    ↓
Dense (128 → 256) + ReLU + BatchNorm
    ↓
Dropout (0.6)
    ↓
Dense (256 → 3) + Softmax
    ↓
Output (3 classes)
```

---

## References

- **MNE-Python:** https://mne.tools/stable/overview/index.html
- **EEG Band Frequencies:** https://en.wikipedia.org/wiki/Brain_activity#Frequency
- **Welch's Method:** https://en.wikipedia.org/wiki/Welch%27s_method

---

**Last Updated:** 2025-12-24
**Status:** ✅ Production Ready
