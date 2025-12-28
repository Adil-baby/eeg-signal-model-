"""
Automatic Dataset Preparation Script
====================================
This script automatically detects, converts, and prepares any EEG dataset for training.

It supports multiple dataset structures:
1. Folder-based: Each class in a separate folder (e.g., data/Class0/, data/Class1/)
2. Flat structure: All files in one folder with naming patterns
3. Mixed: Combination of both

Supported file formats: .edf, .npy, .npz, .mat, .csv, .txt
"""

import os
import argparse
import pandas as pd
from pathlib import Path
import json
from collections import defaultdict
import shutil


def find_eeg_files(data_dir, extensions=None):
    """Find all EEG-related files in the data directory.
    
    Args:
        data_dir: Root directory to search
        extensions: List of file extensions to look for (default: common EEG formats)
    
    Returns:
        List of (file_path, relative_path) tuples
    """
    if extensions is None:
        extensions = ['.edf', '.npy', '.npz', '.mat', '.csv', '.txt']
    
    data_dir = Path(data_dir)
    files = []
    
    for ext in extensions:
        for file_path in data_dir.rglob(f'*{ext}'):
            # Skip checkpoints and other non-data folders
            if 'checkpoint' in str(file_path).lower():
                continue
            if 'archive' in str(file_path).lower():
                continue
            if file_path.name.startswith('.'):
                continue
            
            rel_path = file_path.relative_to(data_dir)
            files.append((str(file_path), str(rel_path)))
    
    return files


def detect_dataset_structure(data_dir):
    """Detect the structure of the dataset.
    
    Returns:
        dict with structure information:
        - 'type': 'folder_based', 'flat', or 'mixed'
        - 'classes': dict mapping class_name -> list of files
        - 'suggestions': list of suggestions for the user
    """
    data_dir = Path(data_dir)
    files = find_eeg_files(data_dir)
    
    # Check if files are organized in folders
    folder_classes = defaultdict(list)
    flat_files = []
    
    for full_path, rel_path in files:
        parts = Path(rel_path).parts
        if len(parts) > 1:
            # File is in a subfolder - assume folder name is class
            folder_name = parts[0]
            folder_classes[folder_name].append(rel_path)
        else:
            # File is in root - flat structure
            flat_files.append(rel_path)
    
    structure_info = {
        'type': None,
        'classes': {},
        'suggestions': []
    }
    
    if folder_classes and not flat_files:
        # Pure folder-based structure
        structure_info['type'] = 'folder_based'
        structure_info['classes'] = dict(folder_classes)
        structure_info['suggestions'].append("Detected folder-based structure. Each folder represents a class.")
        
    elif flat_files and not folder_classes:
        # Pure flat structure
        structure_info['type'] = 'flat'
        structure_info['suggestions'].append("Detected flat structure. All files in root directory.")
        structure_info['suggestions'].append("Will attempt to infer classes from filenames.")
        
    elif folder_classes and flat_files:
        # Mixed structure
        structure_info['type'] = 'mixed'
        structure_info['classes'] = dict(folder_classes)
        structure_info['flat_files'] = flat_files
        structure_info['suggestions'].append("Detected mixed structure. Some files in folders, some in root.")
        structure_info['suggestions'].append("Files in folders will use folder name as class.")
        structure_info['suggestions'].append("Files in root will need manual labeling or pattern matching.")
    
    return structure_info, files


def infer_class_from_filename(filename, class_patterns=None):
    """Try to infer class from filename using patterns.
    
    Args:
        filename: Name of the file
        class_patterns: Dict mapping class_name -> list of patterns to match
    
    Returns:
        class_name or None
    """
    if class_patterns is None:
        # Default patterns (case-insensitive)
        class_patterns = {
            'digit': ['digit', 'dig', 'num', 'number', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9'],
            'char': ['char', 'character', 'letter', 'abc'],
            'image': ['image', 'img', 'picture', 'pic'],
            'class0': ['class0', 'class_0', 'cat0', 'category0'],
            'class1': ['class1', 'class_1', 'cat1', 'category1'],
            'class2': ['class2', 'class_2', 'cat2', 'category2'],
        }
    
    filename_lower = filename.lower()
    
    for class_name, patterns in class_patterns.items():
        for pattern in patterns:
            if pattern in filename_lower:
                return class_name
    
    return None


def create_labels_csv(data_dir, output_csv='labels.csv', class_mapping=None, 
                     auto_detect=True, pattern_file=None):
    """Create labels.csv file from dataset structure.
    
    Args:
        data_dir: Root directory of dataset
        output_csv: Output CSV filename
        class_mapping: Dict mapping folder/pattern names to label integers
                      If None, will auto-assign 0, 1, 2, ...
        auto_detect: If True, automatically detect structure
        pattern_file: Optional JSON file with custom class patterns
    
    Returns:
        Path to created labels.csv and statistics dict
    """
    data_dir = Path(data_dir)
    output_path = data_dir / output_csv
    
    # Load custom patterns if provided
    custom_patterns = None
    if pattern_file and os.path.exists(pattern_file):
        with open(pattern_file, 'r') as f:
            custom_patterns = json.load(f)
    
    # Detect structure
    structure_info, all_files = detect_dataset_structure(data_dir)
    
    print(f"\n{'='*60}")
    print(f"Dataset Structure Detection")
    print(f"{'='*60}")
    print(f"Type: {structure_info['type']}")
    for suggestion in structure_info['suggestions']:
        print(f"  - {suggestion}")
    print()
    
    # Build file -> class mapping
    file_to_class = {}
    class_name_to_id = {}
    
    if structure_info['type'] == 'folder_based':
        # Use folder names as classes
        class_names = sorted(structure_info['classes'].keys())
        print(f"Found {len(class_names)} classes in folders:")
        for i, class_name in enumerate(class_names):
            if class_mapping and class_name in class_mapping:
                class_id = class_mapping[class_name]
            else:
                class_id = i
            class_name_to_id[class_name] = class_id
            file_count = len(structure_info['classes'][class_name])
            print(f"  {class_name} -> Label {class_id} ({file_count} files)")
            
            for file_path in structure_info['classes'][class_name]:
                file_to_class[file_path] = class_id
        
    elif structure_info['type'] == 'flat':
        # Try to infer from filenames
        print("Attempting to infer classes from filenames...")
        class_counter = defaultdict(list)
        
        for full_path, rel_path in all_files:
            filename = Path(rel_path).name
            inferred_class = infer_class_from_filename(filename, custom_patterns)
            
            if inferred_class:
                class_counter[inferred_class].append(rel_path)
            else:
                # Unknown class - assign to 'unknown'
                class_counter['unknown'].append(rel_path)
        
        # Assign IDs to detected classes
        sorted_classes = sorted([c for c in class_counter.keys() if c != 'unknown']) + ['unknown']
        print(f"\nDetected classes from filenames:")
        for i, class_name in enumerate(sorted_classes):
            if class_name == 'unknown':
                print(f"  WARNING: {len(class_counter[class_name])} files could not be classified!")
                continue
            if class_mapping and class_name in class_mapping:
                class_id = class_mapping[class_name]
            else:
                class_id = i
            class_name_to_id[class_name] = class_id
            file_count = len(class_counter[class_name])
            print(f"  {class_name} -> Label {class_id} ({file_count} files)")
            
            for file_path in class_counter[class_name]:
                file_to_class[file_path] = class_id
        
    elif structure_info['type'] == 'mixed':
        # Handle folder-based files
        class_names = sorted(structure_info['classes'].keys())
        for i, class_name in enumerate(class_names):
            if class_mapping and class_name in class_mapping:
                class_id = class_mapping[class_name]
            else:
                class_id = i
            class_name_to_id[class_name] = class_id
            
            for file_path in structure_info['classes'][class_name]:
                file_to_class[file_path] = class_id
        
        # Handle flat files
        print(f"\nFound {len(structure_info['flat_files'])} files in root directory.")
        print("Attempting to infer classes from filenames...")
        for rel_path in structure_info['flat_files']:
            filename = Path(rel_path).name
            inferred_class = infer_class_from_filename(filename, custom_patterns)
            
            if inferred_class:
                if inferred_class not in class_name_to_id:
                    # New class from filename
                    new_id = len(class_name_to_id)
                    class_name_to_id[inferred_class] = new_id
                file_to_class[rel_path] = class_name_to_id[inferred_class]
            else:
                print(f"  WARNING: Could not infer class for {rel_path}")
    
    # Create CSV
    rows = []
    for file_path, class_id in sorted(file_to_class.items()):
        rows.append({'file': file_path, 'label': class_id})
    
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    
    # Statistics
    stats = {
        'total_files': len(rows),
        'num_classes': len(class_name_to_id),
        'class_distribution': df['label'].value_counts().to_dict(),
        'class_mapping': {name: id for name, id in class_name_to_id.items()},
        'output_file': str(output_path)
    }
    
    print(f"\n{'='*60}")
    print(f"Labels CSV Created: {output_path}")
    print(f"{'='*60}")
    print(f"Total files: {stats['total_files']}")
    print(f"Number of classes: {stats['num_classes']}")
    print(f"\nClass distribution:")
    for label, count in sorted(stats['class_distribution'].items()):
        class_name = [k for k, v in class_name_to_id.items() if v == label][0]
        print(f"  Label {label} ({class_name}): {count} files")
    
    return output_path, stats


def validate_dataset(data_dir, labels_csv='labels.csv'):
    """Validate the dataset and labels.csv.
    
    Args:
        data_dir: Root directory of dataset
        labels_csv: Path to labels CSV file
    
    Returns:
        dict with validation results
    """
    data_dir = Path(data_dir)
    csv_path = data_dir / labels_csv
    
    if not csv_path.exists():
        return {'valid': False, 'errors': [f'Labels CSV not found: {csv_path}']}
    
    df = pd.read_csv(csv_path)
    
    errors = []
    warnings = []
    
    # Check required columns
    if 'file' not in df.columns or 'label' not in df.columns:
        errors.append("CSV must contain 'file' and 'label' columns")
        return {'valid': False, 'errors': errors}
    
    # Check for missing files
    missing_files = []
    for idx, row in df.iterrows():
        file_path = Path(data_dir) / row['file']
        if not file_path.exists():
            missing_files.append(row['file'])
    
    if missing_files:
        errors.append(f"Found {len(missing_files)} missing files (first 5: {missing_files[:5]})")
    
    # Check label format
    if not df['label'].dtype in [int, 'int64']:
        try:
            df['label'] = df['label'].astype(int)
            warnings.append("Converted labels to integers")
        except:
            errors.append("Labels must be integers")
    
    # Check for negative labels
    if (df['label'] < 0).any():
        warnings.append("Found negative labels (should start from 0)")
    
    # Check class balance
    class_counts = df['label'].value_counts()
    if len(class_counts) > 0:
        min_count = class_counts.min()
        max_count = class_counts.max()
        imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
        if imbalance_ratio > 3:
            warnings.append(f"Class imbalance detected (ratio: {imbalance_ratio:.2f})")
    
    # Check file extensions
    extensions = set()
    for file_path in df['file']:
        ext = Path(file_path).suffix.lower()
        extensions.add(ext)
    
    supported_exts = {'.edf', '.npy', '.npz', '.mat'}
    unsupported = extensions - supported_exts
    if unsupported:
        warnings.append(f"Found unsupported file extensions: {unsupported}")
    
    return {
        'valid': len(errors) == 0,
        'errors': errors,
        'warnings': warnings,
        'stats': {
            'total_files': len(df),
            'num_classes': len(class_counts),
            'class_distribution': class_counts.to_dict(),
            'extensions': list(extensions)
        }
    }


def main():
    parser = argparse.ArgumentParser(
        description='Automatically prepare EEG dataset for training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Auto-detect and create labels.csv
  python scripts/prepare_dataset.py --data-dir data

  # Specify custom class mapping
  python scripts/prepare_dataset.py --data-dir data --class-mapping '{"Digit":0,"Char":1,"Image":2}'

  # Use custom pattern file
  python scripts/prepare_dataset.py --data-dir data --pattern-file patterns.json

  # Validate existing labels.csv
  python scripts/prepare_dataset.py --data-dir data --validate-only
        """
    )
    
    parser.add_argument('--data-dir', required=True, help='Root directory of dataset')
    parser.add_argument('--output-csv', default='labels.csv', help='Output CSV filename (default: labels.csv)')
    parser.add_argument('--class-mapping', type=str, help='JSON string mapping class names to labels, e.g., \'{"Class0":0,"Class1":1}\'')
    parser.add_argument('--pattern-file', help='JSON file with custom filename patterns for class detection')
    parser.add_argument('--validate-only', action='store_true', help='Only validate existing labels.csv, do not create new one')
    parser.add_argument('--no-auto-detect', action='store_true', help='Disable automatic structure detection')
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Error: Data directory does not exist: {data_dir}")
        return
    
    # Parse class mapping if provided
    class_mapping = None
    if args.class_mapping:
        try:
            class_mapping = json.loads(args.class_mapping)
        except json.JSONDecodeError:
            print(f"Error: Invalid JSON in --class-mapping: {args.class_mapping}")
            return
    
    if args.validate_only:
        # Only validate
        print(f"\n{'='*60}")
        print(f"Validating Dataset")
        print(f"{'='*60}")
        result = validate_dataset(data_dir, args.output_csv)
        
        if result['valid']:
            print("✓ Dataset is valid!")
        else:
            print("✗ Dataset has errors:")
            for error in result['errors']:
                print(f"  - {error}")
        
        if result['warnings']:
            print("\nWarnings:")
            for warning in result['warnings']:
                print(f"  - {warning}")
        
        if 'stats' in result:
            print(f"\nStatistics:")
            print(f"  Total files: {result['stats']['total_files']}")
            print(f"  Number of classes: {result['stats']['num_classes']}")
            print(f"  File extensions: {', '.join(result['stats']['extensions'])}")
        
        return
    
    # Create labels.csv
    try:
        output_path, stats = create_labels_csv(
            data_dir,
            output_csv=args.output_csv,
            class_mapping=class_mapping,
            auto_detect=not args.no_auto_detect,
            pattern_file=args.pattern_file
        )
        
        # Validate the created CSV
        print(f"\n{'='*60}")
        print(f"Validating Created Labels CSV")
        print(f"{'='*60}")
        validation = validate_dataset(data_dir, args.output_csv)
        
        if validation['valid']:
            print("✓ Labels CSV is valid and ready for training!")
        else:
            print("✗ Labels CSV has errors:")
            for error in validation['errors']:
                print(f"  - {error}")
        
        if validation['warnings']:
            print("\nWarnings:")
            for warning in validation['warnings']:
                print(f"  - {warning}")
        
        # Save class mapping for reference
        mapping_file = data_dir / 'class_mapping.json'
        with open(mapping_file, 'w') as f:
            json.dump(stats['class_mapping'], f, indent=2)
        print(f"\nClass mapping saved to: {mapping_file}")
        
        print(f"\n{'='*60}")
        print(f"Next Steps:")
        print(f"{'='*60}")
        print(f"1. Review the generated {args.output_csv} file")
        print(f"2. If needed, manually edit the CSV to correct any misclassifications")
        print(f"3. Run training:")
        print(f"   python src/train_high_effort.py --data-dir {data_dir} --labels-csv {args.output_csv}")
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()

