#!/usr/bin/env python3
"""
Combine BERTopic grid-search checkpoint CSV files into a single results table.

Checkpoint files are written by run_single_chunk.py as
    <checkpoints-dir>/.../<run_id>/<model_name>_results_chunk_<chunk_id>.csv
The model name is taken from the file name and the run ID from the folder name.
"""

import argparse
import glob
import os
import re

import pandas as pd

PARAMS = ["min_cluster_size", "n_components", "n_neighbors"]


def extract_model_name(filename):
    """Model name from '{model_name}_results_chunk_{chunk_id}.csv' (may contain underscores)."""
    match = re.match(r"(.+)_results_chunk_\d+\.csv$", os.path.basename(filename))
    return match.group(1) if match else None


def extract_run_id(filepath):
    """Run ID is the name of the folder containing the checkpoint file."""
    return os.path.basename(os.path.dirname(filepath))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Combine BERTopic grid-search checkpoint CSV files across runs."
    )
    parser.add_argument(
        "--checkpoints-dir", type=str, default="results/checkpoints_coherence",
        help="Directory containing the checkpoint CSV files (searched recursively)."
    )
    parser.add_argument(
        "--output-file", type=str,
        default="results/model_comparison/model_comparison_revision.csv",
        help="Path to the output combined CSV file."
    )
    return parser.parse_args()


def main():
    args = parse_args()

    pattern = os.path.join(args.checkpoints_dir, "**", "*_results_chunk_*.csv")
    csv_files = sorted(glob.glob(pattern, recursive=True))
    if not csv_files:
        print(f"No CSV files found matching pattern: {pattern}")
        return
    print(f"Found {len(csv_files)} checkpoint files in {args.checkpoints_dir}")

    dfs = []
    for f in csv_files:
        model_name = extract_model_name(f)
        if not model_name:
            print(f"Could not extract model name from '{f}', skipping.")
            continue
        try:
            df = pd.read_csv(f)
        except Exception as e:
            print(f"Error reading {f}: {e}")
            continue

        # Older checkpoints used a different column name
        if "doc_assignment_pct" not in df.columns and "document_coverage" in df.columns:
            df = df.rename(columns={"document_coverage": "doc_assignment_pct"})

        df["model_name"] = model_name
        df["run_id"] = extract_run_id(f)
        df["source_file"] = os.path.relpath(f, args.checkpoints_dir)
        dfs.append(df)

    if not dfs:
        print("No valid checkpoint files to combine.")
        return

    combined = pd.concat(dfs, ignore_index=True)

    # The same combination can appear twice, e.g. after a requeued Slurm job
    keys = ["model_name", "run_id"] + PARAMS
    n_dup = combined.duplicated(keys).sum()
    if n_dup:
        print(f"Warning: {n_dup} duplicated parameter combinations, keeping the last.")
        combined = combined.drop_duplicates(keys, keep="last")

    print("\nCombinations per model and run (compare with generate_chunks.py):")
    print(combined.groupby(["model_name", "run_id"]).size().rename("combinations").to_string())

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    combined.to_csv(args.output_file, index=False)
    print(f"\nSaved {len(combined):,} rows to {args.output_file}")


if __name__ == "__main__":
    main()
