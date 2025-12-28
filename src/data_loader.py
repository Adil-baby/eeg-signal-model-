import os
import numpy as np
import pandas as pd
from scipy import io as spio
from mne.filter import filter_data
try:
    import mne
except Exception:
    mne = None
from torch.utils.data import Dataset


def _load_signal(path):
    path = os.path.abspath(path)
    ext = os.path.splitext(path)[1].lower()
    sfreq = None
    if ext == '.npy':
        arr = np.load(path)
    elif ext == '.npz':
        npz = np.load(path)
        # prefer arrays named 'arr' or take the first
        if 'arr' in npz:
            arr = npz['arr']
        else:
            arr = npz[list(npz.files)[0]]
    elif ext == '.mat':
        mat = spio.loadmat(path)
        # heuristic: choose the largest ndarray inside mat
        arrays = {k: v for k, v in mat.items() if isinstance(v, np.ndarray)}
        if not arrays:
            raise RuntimeError(f'No arrays found in {path}')
        # pick the largest
        key = max(arrays.keys(), key=lambda k: arrays[k].size)
        arr = arrays[key]
    elif ext == '.edf':
        if mne is None:
            raise RuntimeError('MNE is required to read .edf files. Install `mne` or convert files to .npy')
        raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
        arr = raw.get_data()
        sfreq = float(raw.info.get('sfreq', sfreq or 0.0))
    else:
        raise RuntimeError(f'Unsupported extension: {ext}')

    arr = np.asarray(arr, dtype=float)
    # standardize shape to (n_channels, n_times)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    elif arr.ndim == 2:
        # guess orientation: if first dim is smaller than second and <=128 treat as channels
        # if shape is (time, channels) we transpose
        if arr.shape[0] > arr.shape[1] and arr.shape[0] > 128:
            arr = arr.T
    else:
        # try to squeeze
        arr = arr.reshape(arr.shape[0], -1)

    return arr, sfreq


def preprocess(signal, sfreq=250.0, l_freq=1.0, h_freq=40.0, notch_freq=50.0):
    """Apply stronger filtering and preprocessing.

    signal: np.ndarray, shape (n_channels, n_times)
    Returns: filtered, baseline-corrected, z-scored signal
    """
    sig = np.array(signal, dtype=float, copy=True)
    
    # Apply 50 Hz notch filter if available
    try:
        from mne.filter import notch_filter
        sig = notch_filter(sig, sfreq=sfreq, freqs=50.0, verbose=False)
    except Exception:
        pass
    
    # Bandpass filter
    try:
        sig = filter_data(sig, sfreq=sfreq, l_freq=l_freq, h_freq=h_freq, verbose=False)
    except Exception:
        pass
    
    # Per-channel baseline removal (mean subtraction)
    mean = sig.mean(axis=1, keepdims=True)
    sig = sig - mean
    
    # Per-channel standardization (z-score)
    std = sig.std(axis=1, keepdims=True) + 1e-9
    sig = (sig - sig.mean()) / std
    
    return sig


class EEGDataset(Dataset):
    """PyTorch-friendly dataset. Expects a CSV manifest with `file,label` columns.

    The files can be `.npy`, `.npz` or `.mat`. Each loaded array must be (n_channels, n_times)
    or (n_times, n_channels).
    """

    def __init__(self, data_dir, labels_csv, sfreq=250.0, preprocess_fn=preprocess, to_memory=False):
        self.data_dir = data_dir
        self.sfreq = sfreq
        df = pd.read_csv(os.path.join(data_dir, labels_csv))
        if 'file' not in df.columns or 'label' not in df.columns:
            raise RuntimeError('labels_csv must contain columns `file` and `label`')
        self.entries = []
        for _, row in df.iterrows():
            f = row['file']
            if not os.path.isabs(f):
                f = os.path.join(data_dir, f)
            self.entries.append((f, int(row['label'])))

        self.preprocess_fn = preprocess_fn
        self.to_memory = to_memory
        self.cache = [None] * len(self.entries) if to_memory else None

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        path, label = self.entries[idx]
        if self.to_memory and self.cache[idx] is not None:
            sig = self.cache[idx]
            file_sfreq = None
        else:
            sig, file_sfreq = _load_signal(path)
            use_sfreq = file_sfreq if (file_sfreq is not None and file_sfreq > 0) else self.sfreq
            sig = self.preprocess_fn(sig, sfreq=use_sfreq)
            if self.to_memory:
                self.cache[idx] = sig

        # return (n_channels, n_times), label
        return sig.astype('float32'), int(label)
