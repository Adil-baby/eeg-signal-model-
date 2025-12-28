"""
Quick Start Example
===================
This script demonstrates how to use the dataset preparation scripts programmatically.

You can also use the command-line interface - see scripts/README.md
"""

from pathlib import Path
import sys
import subprocess


def example_1_basic_setup():
    """Example 1: Basic automatic setup"""
    print("Example 1: Basic automatic setup")
    print("-" * 50)
    print("Command:")
    print("  python scripts/setup_new_dataset.py --data-dir data")
    print()
    print("What it does:")
    print("  - Detects your dataset structure")
    print("  - Creates labels.csv automatically")
    print("  - Validates everything")
    print()


def example_2_with_conversion():
    """Example 2: Setup with file format conversion"""
    print("Example 2: Setup with file format conversion")
    print("-" * 50)
    print("Command:")
    print("  python scripts/setup_new_dataset.py --data-dir data --convert-to-npy")
    print()
    print("What it does:")
    print("  - Converts all files to .npy format first")
    print("  - Then creates labels.csv")
    print("  - Useful if you have .mat or other formats")
    print()


def example_3_custom_mapping():
    """Example 3: Custom class mapping"""
    print("Example 3: Custom class mapping")
    print("-" * 50)
    print("Command:")
    print('  python scripts/setup_new_dataset.py --data-dir data --class-mapping \'{"Happy":0,"Sad":1,"Neutral":2}\'')
    print()
    print("What it does:")
    print("  - Maps class names to specific label numbers")
    print("  - Useful when you want specific label assignments")
    print()


def example_4_validate_only():
    """Example 4: Validate existing dataset"""
    print("Example 4: Validate existing dataset")
    print("-" * 50)
    print("Command:")
    print("  python scripts/prepare_dataset.py --data-dir data --validate-only")
    print()
    print("What it does:")
    print("  - Checks if labels.csv is valid")
    print("  - Reports missing files, class imbalance, etc.")
    print("  - Does not create new files")
    print()


def example_5_convert_only():
    """Example 5: Convert files only"""
    print("Example 5: Convert files only")
    print("-" * 50)
    print("Command:")
    print("  python scripts/convert_dataset.py --input-dir data --output-dir data_npy --format npy")
    print()
    print("What it does:")
    print("  - Converts all files to .npy format")
    print("  - Preserves directory structure")
    print("  - Does not create labels.csv")
    print()


def show_dataset_structures():
    """Show example dataset structures"""
    print("\n" + "=" * 70)
    print("Supported Dataset Structures")
    print("=" * 70)
    
    print("\n1. Folder-Based Structure (Most Common):")
    print("""
    data/
    ├── Class0/
    │   ├── file1.edf
    │   └── file2.edf
    ├── Class1/
    │   ├── file1.edf
    │   └── file2.edf
    └── Class2/
        └── ...
    """)
    print("   → Each folder = one class")
    print("   → Files in Class0/ get label 0, etc.")
    
    print("\n2. Flat Structure:")
    print("""
    data/
    ├── class0_sample1.edf
    ├── class0_sample2.edf
    ├── class1_sample1.edf
    └── class1_sample2.edf
    """)
    print("   → All files in root directory")
    print("   → Classes inferred from filenames")
    
    print("\n3. Mixed Structure:")
    print("""
    data/
    ├── Class0/
    │   └── file1.edf
    ├── Class1/
    │   └── file1.edf
    └── root_file.edf
    """)
    print("   → Combination of both")
    print("   → Folder files use folder names, root files use filename patterns")


def main():
    print("=" * 70)
    print("Dataset Preparation Scripts - Quick Start Examples")
    print("=" * 70)
    print()
    
    example_1_basic_setup()
    example_2_with_conversion()
    example_3_custom_mapping()
    example_4_validate_only()
    example_5_convert_only()
    
    show_dataset_structures()
    
    print("\n" + "=" * 70)
    print("For more details, see: scripts/README.md")
    print("=" * 70)


if __name__ == '__main__':
    main()

