#!/usr/bin/env python3
"""
Run all BERTopic grid-search chunks locally, one after another, with
scripts/topic_modeling/run_single_chunk.py. On an HPC cluster, the Slurm array job runs the
same chunks in parallel instead.

Checkpoints are written to <output-dir>/<model-name>/<run-id>/, the same layout
as the Slurm job, so combine_checkpoint_results.py works for both.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Run all BERTopic grid-search chunks locally.")
    parser.add_argument("--model-name", required=True, help="e.g. robbert, qwen3")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--chunk-dir", default="chunks")
    parser.add_argument("--embeddings-dir", default="embeddings/topic_modeling")
    parser.add_argument("--output-dir", default="results/checkpoints_coherence",
                        help="Base directory; the model name is added as a subfolder.")
    parser.add_argument("--input-data", default="data/clustering/sentences_for_topic_modeling.csv")
    parser.add_argument("--input-tokens",
                        default="data/clustering/sentences_for_topic_modeling_tokens.pkl")
    parser.add_argument("--input-stopwords", default="config/stopwords-nl-extended.txt")
    parser.add_argument("--seed", type=int, default=42, help="UMAP random seed (default: 42).")
    return parser.parse_args()


def main():
    args = parse_args()

    embedding_files = sorted(Path(args.embeddings_dir).glob(f"*{args.model_name}*.npy"))
    if not embedding_files:
        raise FileNotFoundError(
            f"No embedding file found in {args.embeddings_dir} matching *{args.model_name}*.npy")
    if len(embedding_files) > 1:
        raise ValueError(
            f"Several embedding files match *{args.model_name}*.npy in {args.embeddings_dir}: "
            f"{[f.name for f in embedding_files]}. Keep one, or use a more specific --model-name.")
    embedding_file = embedding_files[0]

    for path in (args.input_data, args.input_tokens, args.input_stopwords):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Input file not found: {path}")

    chunk_files = sorted(Path(args.chunk_dir).glob("chunk_*.json"),
                         key=lambda p: int(p.stem.split("_")[1]))
    if not chunk_files:
        raise FileNotFoundError(f"No chunk_*.json files found in {args.chunk_dir}")

    output_dir = str(Path(args.output_dir) / args.model_name)
    print(f"Model: {args.model_name} | Embedding: {embedding_file} | Seed: {args.seed}")
    print(f"Found {len(chunk_files)} chunks. Checkpoints: {output_dir}/{args.run_id}/")

    for chunk_file in chunk_files:
        chunk_id = int(chunk_file.stem.split("_")[1])
        print(f"\nRunning chunk {chunk_id}")

        cmd = [
            sys.executable, "scripts/topic_modeling/run_single_chunk.py",
            "--model-name", args.model_name,
            "--chunk-id", str(chunk_id),
            "--run-id", args.run_id,
            "--input-embeddings", str(embedding_file),
            "--chunk-dir", args.chunk_dir,
            "--output-dir", output_dir,
            "--input-data", args.input_data,
            "--input-tokens", args.input_tokens,
            "--input-stopwords", args.input_stopwords,
            "--seed", str(args.seed),
        ]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
