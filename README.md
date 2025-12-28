# EEG imagined-speech training pipeline

This project provides a starter pipeline to train a PyTorch model on the "Kumar's EEG imagined speech" dataset.

Overview
- Flexible data loader supporting `.npy`, `.npz`, and `.mat` signals with a CSV manifest (`file,label`).
- Preprocessing: notch + bandpass filters (via `mne.filter.filter_data`), per-channel standardization.
- Model: simple CNN + LSTM classifier (in `src/model.py`).
- Training script: `src/train.py` (train/val split, checkpoints, basic accuracy logging).

Quick start (Windows, `cmd.exe`)

1. Install Python environment and dependencies:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r "f:/coding_files/anish 2/requirements.txt"
```

2. Download the Kaggle dataset and place the extracted files under a local `data/` directory inside the project (for example `f:/coding_files/anish 2/data/`).

3. Create a CSV manifest called `labels.csv` in the `data/` directory with two columns: `file,label` where `file` is a path to the signal file (relative to `data/` or absolute) and `label` is an integer class id. Example:

```
file,label
subject1_trial001.npy,0
subject1_trial002.npy,1
...
```

If the dataset already contains a labels file, adapt it to that two-column format. If you're not sure about your dataset layout, upload or tell me the directory listing and I will adapt the loader.

4. Run training (example): use the current training script `train_high_effort.py` which implements the ensemble pipeline.

```cmd
python "f:/coding_files/anish 2/src/train_high_effort.py" --data-dir "f:/coding_files/anish 2/data" --labels-csv labels.csv --epochs 200 --batch-size 128 --lr 1e-3 --num-classes 3
```

If you only want to evaluate or run inference using the trained models, use the main run folder created after training:

```cmd
python "f:/coding_files/anish 2/src/test_model.py" --sample-idx 5 --run-dir "data/checkpoints/run_2025-12-24_09-12-36_high_effort/"
```

What I need from you next
- Either upload (or paste) a small directory listing of the dataset you downloaded, or tell me how the files are organized (file formats and where labels are stored). I will then adapt the loader to match the dataset exactly and can run further changes for you.

Notes
- This is a starter pipeline and will likely need tuning for this EEG dataset: channel ordering, sampling frequency (`sfreq`), epoch windows, augmentations, and model capacity.
