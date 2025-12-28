"""
Complete Dataset Setup Script
==============================
One-stop script to prepare any new dataset for training.

This script:
1. Detects dataset structure
2. Converts files to compatible formats if needed
3. Creates labels.csv automatically
4. Validates the dataset
5. Provides summary and next steps
"""

import os
import argparse
from pathlib import Path
import json
import subprocess
import sys


def run_script(script_name, args_list):
    """Run a Python script and return success status."""
    script_path = Path(__file__).parent / script_name
    cmd = [sys.executable, str(script_path)] + args_list
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(result.stdout)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error running {script_name}:", file=sys.stderr)
        print(e.stdout, file=sys.stderr)
        print(e.stderr, file=sys.stderr)
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Complete dataset setup: detect, convert, and prepare for training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This script automates the entire dataset preparation process:
1. Detects your dataset structure
2. Optionally converts files to .npy format
3. Creates labels.csv automatically
4. Validates the dataset
5. Shows you what to do next

Examples:
  # Full automatic setup
  python scripts/setup_new_dataset.py --data-dir data

  # Setup with file conversion
  python scripts/setup_new_dataset.py --data-dir data --convert-to-npy

  # Setup with custom class mapping
  python scripts/setup_new_dataset.py --data-dir data --class-mapping '{"Dog":0,"Cat":1,"Bird":2}'
        """
    )
    
    parser.add_argument('--data-dir', required=True, help='Root directory of your dataset')
    parser.add_argument('--convert-to-npy', action='store_true',
                       help='Convert all files to .npy format first')
    parser.add_argument('--output-dir', help='Output directory for converted files (if --convert-to-npy)')
    parser.add_argument('--class-mapping', type=str,
                       help='JSON string mapping class names to labels')
    parser.add_argument('--pattern-file', help='JSON file with custom filename patterns')
    parser.add_argument('--output-csv', default='labels.csv', help='Output CSV filename')
    parser.add_argument('--skip-validation', action='store_true',
                       help='Skip final validation step')
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Error: Data directory does not exist: {data_dir}")
        return 1
    
    print(f"\n{'='*70}")
    print(f"Complete Dataset Setup")
    print(f"{'='*70}")
    print(f"Data directory: {data_dir}")
    print()
    
    # Step 1: Convert files if requested
    if args.convert_to_npy:
        print(f"{'='*70}")
        print(f"Step 1: Converting files to .npy format")
        print(f"{'='*70}")
        
        output_dir = args.output_dir or data_dir
        convert_args = [
            '--input-dir', str(data_dir),
            '--output-dir', str(output_dir),
            '--format', 'npy'
        ]
        
        if not run_script('convert_dataset.py', convert_args):
            print("Warning: File conversion had errors. Continuing anyway...")
        
        # Update data_dir if files were converted to a different directory
        if args.output_dir:
            data_dir = Path(args.output_dir)
            print(f"\nNote: Using converted files in: {data_dir}")
    
    # Step 2: Create labels.csv
    print(f"\n{'='*70}")
    print(f"Step 2: Creating labels.csv")
    print(f"{'='*70}")
    
    prepare_args = [
        '--data-dir', str(data_dir),
        '--output-csv', args.output_csv
    ]
    
    if args.class_mapping:
        prepare_args.extend(['--class-mapping', args.class_mapping])
    
    if args.pattern_file:
        prepare_args.extend(['--pattern-file', args.pattern_file])
    
    if not run_script('prepare_dataset.py', prepare_args):
        print("Error: Failed to create labels.csv")
        return 1
    
    # Step 3: Validate
    if not args.skip_validation:
        print(f"\n{'='*70}")
        print(f"Step 3: Validating dataset")
        print(f"{'='*70}")
        
        validate_args = [
            '--data-dir', str(data_dir),
            '--validate-only',
            '--output-csv', args.output_csv
        ]
        
        run_script('prepare_dataset.py', validate_args)
    
    # Step 4: Summary and next steps
    print(f"\n{'='*70}")
    print(f"Setup Complete!")
    print(f"{'='*70}")
    
    labels_csv_path = data_dir / args.output_csv
    class_mapping_path = data_dir / 'class_mapping.json'
    
    print(f"\nGenerated files:")
    print(f"  - {labels_csv_path}")
    if class_mapping_path.exists():
        print(f"  - {class_mapping_path}")
    
    print(f"\nNext steps:")
    print(f"1. Review {args.output_csv} to ensure labels are correct")
    print(f"2. If needed, manually edit the CSV to fix any misclassifications")
    print(f"3. Start training:")
    print(f"   python src/train_high_effort.py --data-dir {data_dir} --labels-csv {args.output_csv}")
    
    print(f"\n{'='*70}")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())

