"""
Dataset Format Conversion Script
==================================
Converts EEG files between different formats and ensures compatibility.

Supported conversions:
- Any format -> .npy (NumPy array)
- .csv/.txt -> .npy (if they contain time-series data)
- Batch conversion of entire directories
"""

import os
import argparse
import numpy as np
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import shutil

try:
    import mne
    MNE_AVAILABLE = True
except ImportError:
    MNE_AVAILABLE = False
    print("Warning: MNE not available. .edf conversion will be limited.")

try:
    from scipy import io as spio
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("Warning: scipy not available. .mat conversion will be limited.")


def load_signal(path):
    """Load signal from various formats.
    
    Returns:
        tuple: (signal_array, sampling_frequency)
    """
    path = Path(path)
    ext = path.suffix.lower()
    sfreq = None
    
    if ext == '.npy':
        arr = np.load(path)
    elif ext == '.npz':
        npz = np.load(path)
        if 'arr' in npz:
            arr = npz['arr']
        else:
            arr = npz[list(npz.files)[0]]
    elif ext == '.mat':
        if not SCIPY_AVAILABLE:
            raise RuntimeError('scipy required for .mat files')
        mat = spio.loadmat(path)
        arrays = {k: v for k, v in mat.items() if isinstance(v, np.ndarray)}
        if not arrays:
            raise RuntimeError(f'No arrays found in {path}')
        key = max(arrays.keys(), key=lambda k: arrays[k].size)
        arr = arrays[key]
    elif ext == '.edf':
        if not MNE_AVAILABLE:
            raise RuntimeError('MNE required for .edf files')
        raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
        arr = raw.get_data()
        sfreq = float(raw.info.get('sfreq', 0.0))
    elif ext in ['.csv', '.txt']:
        # Try to load as CSV/TXT
        try:
            df = pd.read_csv(path, header=None)
            arr = df.values
            if arr.shape[0] < arr.shape[1]:
                # Transpose if needed (assume rows are channels)
                arr = arr.T
        except Exception as e:
            raise RuntimeError(f'Could not load {ext} file: {e}')
    else:
        raise RuntimeError(f'Unsupported extension: {ext}')
    
    arr = np.asarray(arr, dtype=np.float32)
    
    # Ensure shape is (n_channels, n_times)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    elif arr.ndim == 2:
        # Guess orientation
        if arr.shape[0] > arr.shape[1] and arr.shape[0] > 128:
            arr = arr.T
    else:
        arr = arr.reshape(arr.shape[0], -1)
    
    return arr, sfreq


def convert_file(input_path, output_path, format='npy', preserve_structure=True):
    """Convert a single file to target format.
    
    Args:
        input_path: Path to input file
        output_path: Path to output file
        format: Target format ('npy', 'npz')
        preserve_structure: If True, preserve directory structure
    
    Returns:
        bool: Success status
    """
    try:
        signal, sfreq = load_signal(input_path)
        
        # Create output directory if needed
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == 'npy':
            np.save(output_path, signal)
        elif format == 'npz':
            save_dict = {'signal': signal}
            if sfreq is not None:
                save_dict['sfreq'] = sfreq
            np.savez(output_path, **save_dict)
        else:
            raise ValueError(f'Unsupported output format: {format}')
        
        return True
    except Exception as e:
        print(f"Error converting {input_path}: {e}")
        return False


def convert_directory(input_dir, output_dir, target_format='npy', 
                      extensions=None, preserve_structure=True):
    """Convert all files in a directory.
    
    Args:
        input_dir: Input directory
        output_dir: Output directory
        target_format: Target format ('npy' or 'npz')
        extensions: List of extensions to convert (None = all supported)
        preserve_structure: If True, preserve directory structure
    
    Returns:
        dict with conversion statistics
    """
    if extensions is None:
        extensions = ['.edf', '.npy', '.npz', '.mat', '.csv', '.txt']
    
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    
    # Find all files
    files_to_convert = []
    for ext in extensions:
        for file_path in input_dir.rglob(f'*{ext}'):
            # Skip checkpoints and hidden files
            if 'checkpoint' in str(file_path).lower():
                continue
            if file_path.name.startswith('.'):
                continue
            files_to_convert.append(file_path)
    
    if not files_to_convert:
        print(f"No files found to convert in {input_dir}")
        return {'converted': 0, 'failed': 0, 'skipped': 0}
    
    print(f"Found {len(files_to_convert)} files to convert")
    print(f"Target format: {target_format}")
    print(f"Output directory: {output_dir}")
    
    converted = 0
    failed = 0
    skipped = 0
    
    for file_path in tqdm(files_to_convert, desc="Converting"):
        # Determine output path
        if preserve_structure:
            rel_path = file_path.relative_to(input_dir)
            output_path = output_dir / rel_path
        else:
            output_path = output_dir / file_path.name
        
        # Change extension
        output_path = output_path.with_suffix(f'.{target_format}')
        
        # Skip if already in target format and same location
        if file_path.suffix == f'.{target_format}' and file_path.parent == output_path.parent:
            skipped += 1
            continue
        
        # Convert
        if convert_file(file_path, output_path, format=target_format, preserve_structure=preserve_structure):
            converted += 1
        else:
            failed += 1
    
    stats = {
        'converted': converted,
        'failed': failed,
        'skipped': skipped,
        'total': len(files_to_convert)
    }
    
    return stats


def main():
    parser = argparse.ArgumentParser(
        description='Convert EEG dataset files to a standard format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert all files in data/ to .npy format
  python scripts/convert_dataset.py --input-dir data --output-dir data_converted --format npy

  # Convert only .edf files
  python scripts/convert_dataset.py --input-dir data --output-dir data_converted --extensions .edf

  # Convert single file
  python scripts/convert_dataset.py --input-file data/sample.edf --output-file data/sample.npy
        """
    )
    
    parser.add_argument('--input-dir', help='Input directory to convert')
    parser.add_argument('--output-dir', help='Output directory for converted files')
    parser.add_argument('--input-file', help='Single file to convert')
    parser.add_argument('--output-file', help='Output file path (for single file conversion)')
    parser.add_argument('--format', default='npy', choices=['npy', 'npz'], 
                       help='Target format (default: npy)')
    parser.add_argument('--extensions', nargs='+', 
                       help='File extensions to convert (default: all supported)')
    parser.add_argument('--no-preserve-structure', action='store_true',
                       help='Flatten directory structure in output')
    
    args = parser.parse_args()
    
    if args.input_file:
        # Single file conversion
        if not args.output_file:
            print("Error: --output-file required when using --input-file")
            return
        
        input_path = Path(args.input_file)
        if not input_path.exists():
            print(f"Error: Input file does not exist: {input_path}")
            return
        
        success = convert_file(input_path, args.output_file, format=args.format)
        if success:
            print(f"✓ Converted {input_path} -> {args.output_file}")
        else:
            print(f"✗ Failed to convert {input_path}")
    
    elif args.input_dir:
        # Directory conversion
        if not args.output_dir:
            print("Error: --output-dir required when using --input-dir")
            return
        
        input_dir = Path(args.input_dir)
        if not input_dir.exists():
            print(f"Error: Input directory does not exist: {input_dir}")
            return
        
        stats = convert_directory(
            args.input_dir,
            args.output_dir,
            target_format=args.format,
            extensions=args.extensions,
            preserve_structure=not args.no_preserve_structure
        )
        
        print(f"\n{'='*60}")
        print(f"Conversion Complete")
        print(f"{'='*60}")
        print(f"Total files: {stats['total']}")
        print(f"Converted: {stats['converted']}")
        print(f"Failed: {stats['failed']}")
        print(f"Skipped: {stats['skipped']}")
    
    else:
        parser.print_help()


if __name__ == '__main__':
    main()

