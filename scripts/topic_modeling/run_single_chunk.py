#!/usr/bin/env python3
"""
Run one chunk of the BERTopic grid search.

For every (min_cluster_size, n_components, n_neighbors) combination in the chunk,
BERTopic is fitted on the precomputed embeddings of the unique sentences, and the
evaluation metrics are appended to a checkpoint CSV. Finished combinations are
skipped on a rerun, so interrupted chunks can resume.

Model settings and metric definitions come from bertopic_config.py, which is
shared with save_best_models.py, seed_stability.py and hierarchical_merging.py.
"""

import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd
from gensim.corpora import Dictionary

from bertopic_config import (DEFAULT_SEED, PARAMS, SENTENCES_FILE, STOPWORDS_FILE, TOKENS_FILE,
                             build_model, get_c_v, get_coverage, get_npmi, get_nr_topics,
                             get_top_words, get_topic_diversity, load_stopwords,
                             load_unique_sentences)


# ============================================================
# Argument parser
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Run BERTopic grid search chunk.")

    parser.add_argument("--model-name", type=str, required=True,
                        help="Model name (e.g. robbert, qwen3).")
    parser.add_argument("--chunk-id", type=int, required=True,
                        help="Chunk ID (integer).")
    parser.add_argument("--chunk-dir", type=str, default="chunks",
                        help="Directory containing chunk files.")
    parser.add_argument("--input-data", type=str, default=SENTENCES_FILE,
                        help="CSV or Excel file with the sentences used for topic modeling.")
    parser.add_argument("--text-column", type=str, default="sentence",
                        help="Column name containing the sentences.")
    parser.add_argument("--input-embeddings", type=str, required=True,
                        help="NumPy .npy file with the embeddings of the unique sentences.")
    parser.add_argument("--input-tokens", type=str, default=TOKENS_FILE,
                        help="Pickle file with the tokenized sentences (tokenize_texts.py).")
    parser.add_argument("--input-stopwords", type=str, default=STOPWORDS_FILE,
                        help="Text file containing Dutch stopwords, one per line.")
    parser.add_argument("--output-dir", type=str, default="results/checkpoints_coherence/",
                        help="Base output directory for checkpoints.")
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="UMAP random seed (default: 42).")

    return parser.parse_args()


# ============================================================
# Main
# ============================================================
def main():
    args = parse_args()
    model_name, chunk_id = args.model_name, args.chunk_id

    # --------------------------------------------------------
    # Output and chunk parameters
    # --------------------------------------------------------
    run_dir = os.path.join(args.output_dir, args.run_id)
    os.makedirs(run_dir, exist_ok=True)
    checkpoint_file = os.path.join(run_dir, f"{model_name}_results_chunk_{chunk_id}.csv")

    chunk_file = os.path.join(args.chunk_dir, f"chunk_{chunk_id}.json")
    if not os.path.exists(chunk_file):
        raise FileNotFoundError(f"Chunk file not found: {chunk_file}")
    with open(chunk_file, "r") as f:
        chunk_combinations = json.load(f)
    if len(chunk_combinations) == 0:
        print(f"Warning: Chunk {chunk_id} is empty. Nothing to do.")
        return

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------
    _, sentences_clean = load_unique_sentences(args.input_data, args.text_column)

    embeddings = np.load(args.input_embeddings)
    if len(embeddings) != len(sentences_clean):
        raise ValueError(f"{len(embeddings):,} embeddings but {len(sentences_clean):,} sentences.")

    with open(args.input_tokens, "rb") as f:
        tokenized_texts = pickle.load(f)
    dictionary = Dictionary(tokenized_texts)

    stopwords = load_stopwords(args.input_stopwords)

    print(f"[{model_name}] Chunk {chunk_id}: {len(chunk_combinations)} combinations, "
          f"{len(sentences_clean):,} unique sentences, seed {args.seed}")

    # --------------------------------------------------------
    # Checkpointing
    # --------------------------------------------------------
    if os.path.exists(checkpoint_file):
        existing = pd.read_csv(checkpoint_file)
        processed = {tuple(row) for row in existing[PARAMS].values}
    else:
        existing = pd.DataFrame()
        processed = set()

    # --------------------------------------------------------
    # Grid search execution
    # --------------------------------------------------------
    for mcs, ncomp, nnei in chunk_combinations:
        if (mcs, ncomp, nnei) in processed:
            print(f"Skipping completed: {(mcs, ncomp, nnei)}")
            continue

        print(f"[{model_name}] Running: mcs={mcs}, nc={ncomp}, nn={nnei}")

        topic_model = build_model(mcs, ncomp, nnei, stopwords, seed=args.seed)
        topic_model.fit_transform(sentences_clean, embeddings)

        top_words = get_top_words(topic_model, top_n=10)
        result = {
            "min_cluster_size": mcs,
            "n_components": ncomp,
            "n_neighbors": nnei,
            "seed": args.seed,
            "diversity_score": get_topic_diversity(top_words),
            "c_v_score": get_c_v(top_words, tokenized_texts, dictionary),
            "npmi": get_npmi(top_words, tokenized_texts, dictionary),
            "doc_assignment_pct": get_coverage(topic_model),
            "number_of_topics": get_nr_topics(topic_model),
        }

        # Append to checkpoint after every combination
        existing = pd.concat([existing, pd.DataFrame([result])], ignore_index=True)
        existing.to_csv(checkpoint_file, index=False)

    print(f"[{model_name}] Finished chunk {chunk_id}. Results saved to {checkpoint_file}")


if __name__ == "__main__":
    main()
