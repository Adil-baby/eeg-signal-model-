#!/usr/bin/env python3
"""Interactive runner to call the ensemble test multiple times.

Usage (interactive):
  python scripts/run_ensemble_repeats.py

Or pass args:
  python scripts/run_ensemble_repeats.py --runs 10 --sample-idx r

Set `--sample-idx r` for a random sample each run, or an integer index to fix.
"""
import argparse
import sys

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', type=int, default=None, help='Number of times to run (interactive if omitted)')
    p.add_argument('--sample-idx', default=None, help="Sample index or 'r' for random (interactive if omitted)")
    p.add_argument('--data-dir', default='data', help='Path to data directory')
    p.add_argument('--run-dir', default='run_2025-12-24_09-12-36_high_effort', help='Checkpoint run folder name')
    args = p.parse_args()

    # Add the project root to sys.path
    import os
    import sys
    script_dir = os.path.dirname(__file__)
    sys.path.append(os.path.join(script_dir, '..'))

    if args.runs is None:
        try:
            args.runs = int(input('How many times would you like to run the ensemble prediction? '))
        except Exception:
            print('Invalid number, exiting.')
            return

    if args.sample_idx is None:
        si = input("Enter sample index, or 'r' for random (press Enter for random): ").strip()
        args.sample_idx = si if si != '' else 'r'

    # Convert sample index
    sample_idx = None
    if args.sample_idx is not None and args.sample_idx != 'r':
        try:
            sample_idx = int(args.sample_idx)
        except Exception:
            print('Invalid sample index; using random each run.')
            sample_idx = None

    # Import the test function
    try:
        from src.test_model import test_ensemble
    except Exception:
        try:
            # allow running from repo root without package
            from test_model import test_ensemble
        except Exception as e:
            print('Could not import test_ensemble from src/test_model.py:', e)
            sys.exit(1)

    print(f"Running ensemble {args.runs} time(s). run-dir={args.run_dir} data-dir={args.data_dir}")
    for i in range(1, args.runs + 1):
        print('\n' + '='*40)
        print(f'Run {i}/{args.runs}')
        # If sample_idx is None -> random; otherwise pass integer
        si_to_pass = None if (sample_idx is None and args.sample_idx == 'r') else sample_idx
        try:
            test_ensemble(args.data_dir, args.run_dir, sample_idx=si_to_pass, device=None)
        except Exception as e:
            print(f'Error during run {i}:', e)

if __name__ == '__main__':
    main()
