# Complete Guide: Understanding the Code Structure & Using with New Dataset

## 📚 Understanding the Code Structure

### **What This Project Does**
This is an **EEG (brain signal) classification system** that can classify different types of imagined speech (Digit, Char, Image) from EEG recordings. It uses machine learning to train models that can predict which category a brain signal belongs to.

### **Project Structure Overview**

```
your-project/
├── data/                          # Your dataset goes here
│   ├── Digit/                     # EEG files for "Digit" class
│   ├── Char/                      # EEG files for "Char" class  
│   ├── Image/                     # EEG files for "Image" class
│   ├── labels.csv                 # Maps each file to its class (0, 1, or 2)
│   └── checkpoints/               # Trained models saved here
│
├── src/                           # Main code files
│   ├── data_loader.py            # Loads EEG files from disk
│   ├── features.py               # Extracts features from raw EEG
│   ├── model.py                  # Neural network architecture
│   ├── train_high_effort.py     # Main training script (ENSEMBLE)
│   ├── evaluate.py               # Test/evaluate trained models
│   └── test_model.py             # Quick inference on single samples
│
└── requirements.txt              # Python packages needed
```

---

## 🔄 How the Code Works (Step-by-Step)

### **1. Data Loading (`data_loader.py`)**
- Reads your `labels.csv` file which lists all EEG files and their class labels
- Loads each `.edf` file (or `.npy`, `.npz`, `.mat`)
- **Preprocesses** the signal:
  - Removes 50Hz noise (notch filter)
  - Filters to 1-40 Hz (bandpass filter)
  - Normalizes each channel (z-score)

### **2. Feature Extraction (`features.py`)**
Two options:

**Option A: Bandpower Features (RECOMMENDED ⭐)**
- Computes power in 5 frequency bands: Delta, Theta, Alpha, Beta, Gamma
- For 39 channels × 5 bands = **195 features per sample**
- Fast and accurate (98% accuracy)

**Option B: Raw EEG**
- Uses the raw time-series signal
- 39 channels × 1536 timepoints = **59,904 features**
- Slower, less accurate (38% accuracy)

### **3. Model Architecture (`model.py`)**
- **SimpleFFN**: Feedforward neural network for bandpower features
  - Input: 195 features
  - Hidden layers: 256 → 128 neurons
  - Output: 3 classes (Digit, Char, Image)

### **4. Training (`train_high_effort.py`)**
- Trains **multiple models** (ensemble) with different random seeds
- Each model sees a slightly different train/val split
- Uses **Mixup augmentation** for better generalization
- Saves best model for each run
- Combines predictions from all models (ensemble) for final accuracy

### **5. Evaluation (`evaluate.py`)**
- Loads a trained model
- Tests on full dataset
- Generates confusion matrix and classification report

---

## 🚀 How to Use with YOUR New Dataset

### **Step 1: Prepare Your Dataset**

#### **A. Organize Your Files**
Create this folder structure:
```
data/
├── labels.csv          # You'll create this
├── Class0/             # Folder for class 0 samples
│   ├── sample1.edf
│   ├── sample2.edf
│   └── ...
├── Class1/             # Folder for class 1 samples
│   ├── sample1.edf
│   └── ...
└── Class2/             # Folder for class 2 samples (if you have 3 classes)
    └── ...
```

**OR** if you have a different structure, that's fine! Just make sure you can list all files.

#### **B. Create `labels.csv`**
This file maps each EEG file to its class number. Format:
```csv
file,label
Class0/sample1.edf,0
Class0/sample2.edf,0
Class1/sample1.edf,1
Class1/sample2.edf,1
Class2/sample1.edf,2
Class2/sample2.edf,2
```

**Example:** If you have 3 classes (Dog, Cat, Bird), your CSV might look like:
```csv
file,label
Dog/dog1.edf,0
Dog/dog2.edf,0
Cat/cat1.edf,1
Cat/cat2.edf,1
Bird/bird1.edf,2
Bird/bird2.edf,2
```

**Important Notes:**
- `file` column: path relative to `data/` folder OR absolute path
- `label` column: integer starting from 0 (0, 1, 2, ...)
- The number of classes is automatically detected from unique labels

#### **C. Supported File Formats**
- `.edf` (European Data Format) - **Most common for EEG**
- `.npy` (NumPy array)
- `.npz` (Compressed NumPy)
- `.mat` (MATLAB file)

---

### **Step 2: Install Dependencies**

```powershell
# Create virtual environment (optional but recommended)
python -m venv .venv
.venv\Scripts\activate

# Install packages
pip install -r requirements.txt
```

---

### **Step 3: Train Your Model**

#### **Basic Training Command:**
```powershell
python src/train_high_effort.py --data-dir data --labels-csv labels.csv --epochs 200 --batch-size 64
```

#### **Full Command with All Options:**
```powershell
python src/train_high_effort.py `
    --data-dir data `
    --labels-csv labels.csv `
    --n-models 5 `
    --epochs 200 `
    --batch-size 64 `
    --lr 0.001 `
    --device cuda `
    --seed 42
```

**Parameters Explained:**
- `--data-dir`: Path to your data folder (default: `data`)
- `--labels-csv`: Name of your labels file (default: `labels.csv`)
- `--n-models`: Number of models to train in ensemble (default: 5)
- `--epochs`: How many training iterations (default: 200)
- `--batch-size`: Samples per batch (default: 64)
- `--lr`: Learning rate (default: 0.001)
- `--device`: `cuda` for GPU, `cpu` for CPU (auto-detected)
- `--seed`: Random seed for reproducibility (default: 42)

**What Happens During Training:**
1. Loads all EEG files from `labels.csv`
2. Extracts bandpower features (195 features per sample)
3. Splits data: 85% training, 15% validation
4. Trains 5 models with different random seeds
5. Saves best model for each run
6. Combines all models (ensemble) for final prediction
7. Saves everything to `data/checkpoints/run_TIMESTAMP_high_effort/`

**Output Files:**
```
data/checkpoints/run_2025-12-24_09-12-36_high_effort/
├── model_1_best.pth              # Trained model 1
├── model_2_best.pth              # Trained model 2
├── model_3_best.pth              # Trained model 3
├── model_4_best.pth              # Trained model 4
├── model_5_best.pth              # Trained model 5
├── model_*_training_plot.png     # Training curves for each model
├── ensemble_confusion_matrix.png # Final results visualization
├── ensemble_preds.npy            # Predictions on full dataset
├── ensemble_probs.npy            # Prediction probabilities
└── summary.json                  # Training summary
```

---

### **Step 4: Evaluate Your Model**

After training, test your model on the full dataset:

```powershell
python src/evaluate.py `
    --data-dir data `
    --ckpt "data/checkpoints/run_2025-12-24_09-12-36_high_effort/all models/model_4_best.pth" `
    --feature-type bandpower
```

**This will:**
- Load the trained model
- Test on all samples
- Print accuracy, precision, recall, F1-score
- Generate confusion matrix image

---

### **Step 5: Make Predictions on New Samples**

To test a single sample:

```powershell
python src/test_model.py `
    --sample-idx 5 `
    --run-dir "data/checkpoints/run_2025-12-24_09-12-36_high_effort/"
```

---

## 📊 Understanding the Results

### **Confusion Matrix**
Shows how many samples were correctly/incorrectly classified:
```
                Predicted
           Class0  Class1  Class2
True Class0  191     17     22
     Class1   14    210      6
    Class2    10     13    207
```
- **Diagonal** = correct predictions
- **Off-diagonal** = mistakes

### **Classification Report**
```
              precision    recall  f1-score   support
      Class0       0.89      0.83      0.86       230
      Class1       0.88      0.91      0.89       230
      Class2       0.88      0.90      0.89       230
    
    accuracy                           0.88       690
```
- **Precision**: Of samples predicted as Class0, how many were actually Class0?
- **Recall**: Of all actual Class0 samples, how many did we find?
- **F1-score**: Balance between precision and recall
- **Support**: Number of samples in each class

---

## 🔧 Customization for Your Dataset

### **If You Have Different Number of Classes**
The code automatically detects the number of classes from `labels.csv`. Just use labels 0, 1, 2, 3, ... for however many classes you have.

### **If Your EEG Has Different Sampling Rate**
The default is 250 Hz. If your data is different, you can modify:
- In `data_loader.py`: Change `sfreq=250.0` parameter
- In `train_high_effort.py`: Change `sfreq=250.0` when creating dataset

### **If You Have Different Number of Channels**
The code automatically adapts! It will:
- Detect number of channels from your files
- Compute bandpower features: `n_channels × 5 bands`
- Adjust model input size automatically

### **If You Want to Use Raw EEG Instead of Bandpower**
Currently, `train_high_effort.py` uses bandpower. To use raw EEG:
1. Modify `train_high_effort.py` line 60: Change `feature_type='bandpower'` to `feature_type='raw'`
2. Modify model creation: Use `CNNLSTM` instead of `SimpleFFN` (see `model.py`)
3. Note: Raw EEG is slower and less accurate

---

## ❓ Common Questions

### **Q: How do I know if my dataset format is correct?**
A: Run this quick test:
```python
from src.data_loader import EEGDataset
dataset = EEGDataset('data', 'labels.csv')
print(f"Loaded {len(dataset)} samples")
sample, label = dataset[0]
print(f"Sample shape: {sample.shape}, Label: {label}")
```

### **Q: How long does training take?**
A: Depends on:
- Number of samples (690 samples ≈ 5-10 minutes on GPU)
- Number of epochs (200 epochs)
- Number of models in ensemble (5 models)
- GPU vs CPU (GPU is 10-50x faster)

### **Q: What if I get "Out of Memory" error?**
A: Reduce batch size:
```powershell
python src/train_high_effort.py --batch-size 32  # or 16, or 8
```

### **Q: Can I use this for more than 3 classes?**
A: Yes! Just add more labels (0, 1, 2, 3, 4, ...) in your `labels.csv`. The model will automatically adapt.

### **Q: How do I improve accuracy?**
A: Try:
1. More training epochs: `--epochs 300`
2. More models in ensemble: `--n-models 7`
3. Adjust learning rate: `--lr 0.0005` (lower) or `--lr 0.002` (higher)
4. More data (collect more samples)
5. Better preprocessing (adjust filters in `data_loader.py`)

---

## 📝 Quick Reference: Complete Workflow

```powershell
# 1. Prepare your data
#    - Organize files in data/ folder
#    - Create labels.csv

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train model
python src/train_high_effort.py --data-dir data --labels-csv labels.csv --epochs 200

# 4. Evaluate model (replace with your run directory)
python src/evaluate.py --data-dir data --ckpt "data/checkpoints/run_XXXXX_high_effort/all models/model_4_best.pth" --feature-type bandpower

# 5. Check results
#    - Open confusion matrix image
#    - Read classification report in terminal
```

---

## 🎯 Summary

**What you need:**
1. EEG files (`.edf`, `.npy`, `.npz`, or `.mat`)
2. A `labels.csv` file mapping files to classes
3. Python environment with dependencies installed

**What the code does:**
1. Loads and preprocesses EEG signals
2. Extracts bandpower features
3. Trains ensemble of neural networks
4. Saves models and generates visualizations

**What you get:**
1. Trained models (`.pth` files)
2. Accuracy metrics and confusion matrix
3. Ability to classify new EEG samples

**To use with new dataset:**
1. Put your files in `data/` folder
2. Create `labels.csv` with `file,label` columns
3. Run training command
4. Check results in `data/checkpoints/` folder

---

**Need help?** Check the error messages - they usually tell you what's wrong (missing file, wrong format, etc.)

