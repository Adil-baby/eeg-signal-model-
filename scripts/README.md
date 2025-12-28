# Dataset Preparation Scripts

This folder contains scripts to automatically prepare any EEG dataset for training.

## Quick Start

**For a completely new dataset, use the all-in-one script:**

```powershell
python scripts/setup_new_dataset.py --data-dir data
```

This will:
1. Detect your dataset structure
2. Create `labels.csv` automatically
3. Validate everything
4. Tell you what to do next

## Available Scripts

### 1. `setup_new_dataset.py` ⭐ **RECOMMENDED**
**Complete automated setup** - Use this for new datasets.

```powershell
# Basic usage
python scripts/setup_new_dataset.py --data-dir data

# With file format conversion
python scripts/setup_new_dataset.py --data-dir data --convert-to-npy

# With custom class mapping
python scripts/setup_new_dataset.py --data-dir data --class-mapping '{"Dog":0,"Cat":1,"Bird":2}'
```

### 2. `prepare_dataset.py`
**Auto-generate labels.csv** from your dataset structure.

```powershell
# Auto-detect structure and create labels.csv
python scripts/prepare_dataset.py --data-dir data

# Validate existing labels.csv
python scripts/prepare_dataset.py --data-dir data --validate-only

# Use custom class mapping
python scripts/prepare_dataset.py --data-dir data --class-mapping '{"Class0":0,"Class1":1}'
```

**Features:**
- Detects folder-based structure (each folder = one class)
- Detects flat structure (all files in root, infers from filenames)
- Handles mixed structures
- Auto-assigns labels (0, 1, 2, ...) or uses custom mapping
- Validates the generated CSV

### 3. `convert_dataset.py`
**Convert files between formats** (useful if you have unsupported formats).

```powershell
# Convert all files in data/ to .npy format
python scripts/convert_dataset.py --input-dir data --output-dir data_converted --format npy

# Convert only .edf files
python scripts/convert_dataset.py --input-dir data --output-dir data_converted --extensions .edf

# Convert single file
python scripts/convert_dataset.py --input-file data/sample.edf --output-file data/sample.npy
```

**Supported conversions:**
- `.edf` → `.npy` / `.npz`
- `.mat` → `.npy` / `.npz`
- `.csv` / `.txt` → `.npy` / `.npz`
- `.npz` → `.npy`

## Dataset Structure Detection

The scripts automatically detect these structures:

### Structure 1: Folder-Based (Most Common)
```
data/
├── Class0/
│   ├── file1.edf
│   └── file2.edf
├── Class1/
│   ├── file1.edf
│   └── file2.edf
└── Class2/
    └── ...
```
**Result:** Each folder name becomes a class. Files in `Class0/` get label 0, etc.

### Structure 2: Flat Structure
```
data/
├── class0_sample1.edf
├── class0_sample2.edf
├── class1_sample1.edf
└── class1_sample2.edf
```
**Result:** Scripts infer classes from filenames using patterns (e.g., "class0" → label 0).

### Structure 3: Mixed
```
data/
├── Class0/
│   └── file1.edf
├── Class1/
│   └── file1.edf
└── root_file.edf
```
**Result:** Folder-based files use folder names, root files use filename patterns.

## Custom Class Patterns

If your filenames don't match default patterns, create a `patterns.json` file:

```json
{
  "dog": ["dog", "canine", "puppy"],
  "cat": ["cat", "feline", "kitten"],
  "bird": ["bird", "avian", "chicken"]
}
```

Then use:
```powershell
python scripts/prepare_dataset.py --data-dir data --pattern-file patterns.json
```

## Examples

### Example 1: New Dataset with Folder Structure
```powershell
# Your data is organized like:
# data/
#   ├── Happy/
#   ├── Sad/
#   └── Neutral/

python scripts/setup_new_dataset.py --data-dir data
# Creates: data/labels.csv with Happy→0, Sad→1, Neutral→2
```

### Example 2: Custom Class Mapping
```powershell
# You want specific labels:
python scripts/setup_new_dataset.py --data-dir data --class-mapping '{"Happy":0,"Sad":1,"Neutral":2,"Angry":3}'
```

### Example 3: Convert and Prepare
```powershell
# Your files are in .mat format, need conversion:
python scripts/setup_new_dataset.py --data-dir data --convert-to-npy --output-dir data_npy
```

### Example 4: Validate Existing Dataset
```powershell
# Check if your labels.csv is correct:
python scripts/prepare_dataset.py --data-dir data --validate-only
```

## Output Files

After running the scripts, you'll get:

1. **`labels.csv`** - Main file mapping files to labels
   ```csv
   file,label
   Class0/file1.edf,0
   Class1/file1.edf,1
   ```

2. **`class_mapping.json`** - Reference mapping of class names to labels
   ```json
   {
     "Class0": 0,
     "Class1": 1,
     "Class2": 2
   }
   ```

## Troubleshooting

### "No files found"
- Check that your files have supported extensions: `.edf`, `.npy`, `.npz`, `.mat`
- Make sure files aren't in `checkpoints/` or `archives/` folders (these are skipped)

### "Could not infer class"
- Files in root directory without clear naming pattern
- Solution: Organize files into folders, or create a `patterns.json` file

### "Missing files" error
- Some files in `labels.csv` don't exist
- Solution: Check file paths in CSV, make sure they're relative to `data/` directory

### "Class imbalance detected"
- One class has many more samples than others
- This is a warning, not an error. Training will work, but you might want to balance your dataset.

## Next Steps

After running the setup scripts:

1. **Review** the generated `labels.csv` file
2. **Manually edit** if any files are misclassified
3. **Start training:**
   ```powershell
   python src/train_high_effort.py --data-dir data --labels-csv labels.csv
   ```

## Advanced Usage

### Batch Processing Multiple Datasets
```powershell
# Process multiple datasets
foreach ($dir in @("dataset1", "dataset2", "dataset3")) {
    python scripts/setup_new_dataset.py --data-dir $dir
}
```

### Integration with Training Pipeline
```powershell
# Setup and train in one go (PowerShell)
python scripts/setup_new_dataset.py --data-dir data
python src/train_high_effort.py --data-dir data --labels-csv labels.csv
```

## Supported File Formats

**Input formats:**
- `.edf` (European Data Format) - requires `mne` package
- `.npy` (NumPy array)
- `.npz` (Compressed NumPy)
- `.mat` (MATLAB) - requires `scipy` package
- `.csv` / `.txt` (if they contain time-series data)

**Output formats:**
- `.npy` (recommended - fast, standard)
- `.npz` (compressed - smaller files)

## Notes

- The scripts preserve your original files (they don't delete anything)
- If you use `--convert-to-npy`, converted files go to a separate directory
- All scripts work with relative or absolute paths
- Hidden files (starting with `.`) are automatically skipped

