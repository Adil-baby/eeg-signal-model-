import os
import csv

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))


def try_load_npy(path):
    try:
        import numpy as np
    except Exception:
        return None, 'numpy not installed'
    try:
        arr = np.load(path)
        return (arr.shape, str(arr.dtype)), None
    except Exception as e:
        return None, str(e)


def try_load_mat(path):
    try:
        from scipy import io as spio
    except Exception:
        return None, 'scipy not installed'
    try:
        mat = spio.loadmat(path)
        arrays = {k: v for k, v in mat.items() if hasattr(v, 'shape')}
        if not arrays:
            return None, 'no arrays in mat'
        key = max(arrays.keys(), key=lambda k: arrays[k].size)
        a = arrays[key]
        return (a.shape, str(a.dtype)), None
    except Exception as e:
        return None, str(e)


def inspect():
    csv_path = os.path.join(BASE, 'labels.csv')
    if not os.path.exists(csv_path):
        print('labels.csv not found at', csv_path)
        return
    with open(csv_path, newline='') as fh:
        r = csv.DictReader(fh)
        for i, row in enumerate(r):
            rel = row['file']
            label = row['label']
            path = os.path.join(BASE, rel)
            exists = os.path.exists(path)
            size = os.path.getsize(path) if exists else 'N/A'
            info = {'path': path, 'exists': exists, 'size_bytes': size, 'label': label}
            ext = os.path.splitext(path)[1].lower()
            if exists:
                if ext == '.npy' or ext == '.npz':
                    shape_dtype, err = try_load_npy(path)
                    info['shape_dtype'] = shape_dtype
                    info['load_error'] = err
                elif ext == '.mat':
                    shape_dtype, err = try_load_mat(path)
                    info['shape_dtype'] = shape_dtype
                    info['load_error'] = err
                elif ext == '.edf':
                    info['note'] = 'EDF file — requires MNE or pyEDFlib to parse; not loaded here'
                else:
                    info['note'] = 'unknown extension'
            print(i, info)
            if i >= 25:
                break


if __name__ == '__main__':
    inspect()
