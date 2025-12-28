# Complete Dataset Setup Guide

## 🚀 Quick Start (One Command)

**For any new dataset, just run:**

```powershell
python scripts/setup_new_dataset.py --data-dir data
```

That's it! This single command will:
1. ✅ Detect your dataset structure automatically
2. ✅ Create `labels.csv` with proper labels
3. ✅ Validate everything
4. ✅ Tell you exactly what to do next

---

## 📁 What You Need

### Your Dataset Can Be In Any Of These Formats:

**Structure 1: Folder-Based (Recommended)**
```
data/
├── Class0/          ← All files here get label 0
│   ├── file1.edf
│   └── file2.edf
├── Class1/          ← All files here get label 1
│   └── file1.edf
└── Class2/          ← All files here get label 2
    └── file1.edf
```

**Structure 2: Flat (All Files in Root)**
```
data/
├── class0_file1.edf    ← Inferred as label 0
├── class0_file2.edf
├── class1_file1.edf    ← Inferred as label 1
└── class1_file2.edf
```

**Structure 3: Mixed (Combination)**
```
data/
├── Class0/
│   └── file1.edf
└── root_file.edf       ← Uses filename pattern
```

### Supported File Formats:
- ✅ `.edf` (European Data Format - most common for EEG)
- ✅ `.npy` (NumPy array)
- ✅ `.npz` (Compressed NumPy)
- ✅ `.mat` (MATLAB files)
- ✅ `.csv` / `.txt` (if they contain time-series data)

---

## 🎯 Step-by-Step Usage

### Option 1: Fully Automatic (Recommended)

```powershell
# Just put your data in the data/ folder and run:
python scripts/setup_new_dataset.py --data-dir data
```

**Output:**
- `data/labels.csv` - Ready to use!
- `data/class_mapping.json` - Reference file

### Option 2: With File Format Conversion

If your files are in `.mat` or other formats and you want to convert them:

```powershell
python scripts/setup_new_dataset.py --data-dir data --convert-to-npy --output-dir data_npy
```

This converts all files to `.npy` format first, then creates labels.csv.

### Option 3: Custom Class Mapping

If you want specific label numbers for your classes:

```powershell
python scripts/setup_new_dataset.py --data-dir data --class-mapping '{"Happy":0,"Sad":1,"Neutral":2}'
```

### Option 4: Using Custom Filename Patterns

If your filenames don't match default patterns, create `patterns.json`:

```json
{
  "happy": ["happy", "joy", "positive"],
  "sad": ["sad", "sorrow", "negative"],
  "neutral": ["neutral", "calm", "rest"]
}
```

Then:
```powershell
python scripts/setup_new_dataset.py --data-dir data --pattern-file patterns.json
```

---

## 📋 Individual Scripts (Advanced)

### 1. `prepare_dataset.py` - Create Labels CSV

```powershell
# Auto-detect and create labels.csv
python scripts/prepare_dataset.py --data-dir data

# Validate existing labels.csv
python scripts/prepare_dataset.py --data-dir data --validate-only

# Custom class mapping
python scripts/prepare_dataset.py --data-dir data --class-mapping '{"Class0":0,"Class1":1}'
```

### 2. `convert_dataset.py` - Convert File Formats

```powershell
# Convert all files to .npy
python scripts/convert_dataset.py --input-dir data --output-dir data_npy --format npy

# Convert only .edf files
python scripts/convert_dataset.py --input-dir data --output-dir data_npy --extensions .edf

# Convert single file
python scripts/convert_dataset.py --input-file data/sample.edf --output-file data/sample.npy
```

### 3. `setup_new_dataset.py` - Complete Setup

```powershell
# Full automatic setup
python scripts/setup_new_dataset.py --data-dir data

# With conversion
python scripts/setup_new_dataset.py --data-dir data --convert-to-npy
```

---

## ✅ After Setup

Once you've run the setup script:

1. **Review** the generated `labels.csv`:
   ```csv
   file,label
   Class0/file1.edf,0
   Class1/file1.edf,1
   Class2/file1.edf,2
   ```

2. **Manually edit** if needed (some files might be misclassified)

3. **Start training:**
   ```powershell
   python src/train_high_effort.py --data-dir data --labels-csv labels.csv
   ```

---

## 🔍 Validation

The scripts automatically validate your dataset and report:

- ✅ Missing files
- ✅ Class imbalance warnings
- ✅ Unsupported file formats
- ✅ Label format issues

Example output:
```
✓ Dataset is valid!
✓ Labels CSV is valid and ready for training!

Warnings:
  - Class imbalance detected (ratio: 2.5)
  - Found unsupported file extensions: {'.txt'}
```

---

## 🎓 Examples

### Example 1: New EEG Dataset

**Your data:**
```
data/
├── Happy/
│   ├── subject1_trial1.edf
│   └── subject1_trial2.edf
├── Sad/
│   └── subject1_trial1.edf
└── Neutral/
    └── subject1_trial1.edf
```

**Command:**
```powershell
python scripts/setup_new_dataset.py --data-dir data
```

**Result:**
- `labels.csv` created with Happy→0, Sad→1, Neutral→2
- Ready to train!

### Example 2: MATLAB Files

**Your data:**
```
data/
├── Class0/
│   └── sample1.mat
└── Class1/
    └── sample1.mat
```

**Command:**
```powershell
python scripts/setup_new_dataset.py --data-dir data --convert-to-npy
```

**Result:**
- Files converted to `.npy` format
- `labels.csv` created
- Ready to train!

### Example 3: Flat Structure with Custom Names

**Your data:**
```
data/
├── dog_sample1.edf
├── dog_sample2.edf
├── cat_sample1.edf
└── bird_sample1.edf
```

**Create `patterns.json`:**
```json
{
  "dog": ["dog", "canine"],
  "cat": ["cat", "feline"],
  "bird": ["bird", "avian"]
}
```

**Command:**
```powershell
python scripts/setup_new_dataset.py --data-dir data --pattern-file patterns.json
```

---

## 🐛 Troubleshooting

### "No files found"
- Check file extensions (must be `.edf`, `.npy`, `.npz`, `.mat`, `.csv`, `.txt`)
- Files in `checkpoints/` or `archives/` folders are automatically skipped

### "Could not infer class"
- Files in root directory without clear naming pattern
- **Solution:** Organize into folders, or create `patterns.json`

### "Missing files" error
- Some files in `labels.csv` don't exist
- **Solution:** Check file paths - they should be relative to `data/` directory

### "Class imbalance detected"
- One class has many more samples
- **This is a warning, not an error** - training will work, but accuracy might be affected

---

## 📚 More Information

- **Detailed documentation:** `scripts/README.md`
- **Example patterns:** `scripts/example_patterns.json`
- **Quick examples:** `python scripts/quick_start_example.py`

---

## 🎉 Summary

**For 99% of cases, just run:**

```powershell
python scripts/setup_new_dataset.py --data-dir data
```

Then:

```powershell
python src/train_high_effort.py --data-dir data --labels-csv labels.csv
```

That's it! Your dataset is ready for training! 🚀

