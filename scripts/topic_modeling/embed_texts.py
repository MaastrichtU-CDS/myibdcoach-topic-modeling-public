#!/usr/bin/env python3
"""
Embed texts using SentenceTransformers (GPU recommended).

Automatically appends the model name to the output file to prevent overwriting.
"""

import argparse
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import os
import re


def sanitize_filename(s):
    """Remove characters that cannot be used in filenames."""
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', s).lower()


def parse_args():
    parser = argparse.ArgumentParser(description="Generate embeddings using SentenceTransformers.")
    
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="CSV or Excel file with the sentences (is_duplicate rows are skipped)."
    )
    
    parser.add_argument(
        "--text-column",
        type=str,
        required=True,
        help="Name of the column in the Excel file containing the text data."
    )
    
    parser.add_argument(
        "--output_dir", "--output-dir",
        dest="output_dir",
        type=str,
        default="embeddings/topic_modeling",
        help="Output directory"
    )
    
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="specify Hugging Face model ID. E.g., 'NetherlandsForensicInstitute/robbert-2022-dutch-sentence-transformers' or 'Qwen/Qwen3-Embedding-8B'."
    )

    parser.add_argument(
        "--model-name",
        type=str,
        required=True,
        help="Short name used for output directory and filenames (e.g. qwen3, robbert)."
    )
    
    return parser.parse_args()


def main():
    args = parse_args()

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # <model_name>_<input file stem>.npy, e.g. robbert_sentences_for_topic_modeling.npy,
    # the name the rest of the pipeline expects (bertopic_config.EMBEDDINGS_TEMPLATE)
    stem = os.path.splitext(os.path.basename(args.input))[0]
    output_file = os.path.join(output_dir, f"{args.model_name}_{stem}.npy")

    print("=== Loading data ===")
    # check if it's csv or excel
    if args.input.lower().endswith(".csv"):
        df = pd.read_csv(args.input)
    else:
        df = pd.read_excel(args.input)
    
    if args.text_column not in df.columns:
        raise ValueError(f"Column '{args.text_column}' not found in input file.")

    # using the deduplicated sentences for embedding and then reinstating these sentences later
    if "is_duplicate" in df.columns:
        df = df[~df["is_duplicate"].astype(bool)]

    print(f"Duplicates removed.Number of unique sentences to embed: {len(df)}")
    
    sentences = (
        df[args.text_column]
        .astype(str)
        .fillna("")
        .tolist()
    )
    
    print(f"Loaded {len(sentences)} sentences.")

    print(f"=== Loading model: {args.model} ===")
    model = SentenceTransformer(args.model)

    print("=== Generating embeddings ===")
    embeddings = model.encode(
        sentences,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    print(f"=== Saving embeddings to {output_file} ===")
    np.save(output_file, embeddings)

    print("Done.")


if __name__ == "__main__":
    main()
