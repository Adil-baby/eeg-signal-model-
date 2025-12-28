import numpy as np
from scipy import signal as scipy_signal


def compute_bandpower(sig, sfreq=250.0, bands=None):
    """Compute band power features (delta, theta, alpha, beta, gamma).
    
    sig: (n_channels, n_times)
    Returns: (n_channels, n_bands)
    """
    if bands is None:
        bands = {
            'delta': (0.5, 4),
            'theta': (4, 8),
            'alpha': (8, 13),
            'beta': (13, 30),
            'gamma': (30, 50)
        }
    
    # Welch PSD
    freqs, pxx = scipy_signal.welch(sig, sfreq, nperseg=256, axis=1)
    
    powers = []
    for band_name in sorted(bands.keys()):
        low, high = bands[band_name]
        mask = (freqs >= low) & (freqs < high)
        bp = pxx[:, mask].mean(axis=1)  # average PSD in band
        powers.append(bp)
    
    # stack: (n_channels, n_bands)
    return np.column_stack(powers)


def extract_eeg_features(sig, sfreq=250.0, feature_type='bandpower'):
    """Extract various EEG features.
    
    feature_type: 'bandpower' -> band power features
                  'raw' -> raw signal (downsampled)
    """
    if feature_type == 'bandpower':
        # Extract band powers
        bp = compute_bandpower(sig, sfreq=sfreq)
        # Flatten to (n_channels * n_bands,)
        return bp.flatten().astype(np.float32)
    elif feature_type == 'raw':
        # Downsample if too long
        max_len = 512
        if sig.shape[1] > max_len:
            indices = np.linspace(0, sig.shape[1]-1, max_len, dtype=int)
            sig = sig[:, indices]
        return sig.flatten().astype(np.float32)
    else:
        raise ValueError(f'Unknown feature_type: {feature_type}')
