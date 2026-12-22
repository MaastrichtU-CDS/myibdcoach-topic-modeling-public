#!/usr/bin/env python3
"""
Fit the selected BERTopic configuration(s) from top_ranked_models.csv on the
sentence data, save the base model, reduce outliers, and save the reduced model,
together with topic info and per-sentence topic assignments (with sentence_id /
message_id so every assignment can be traced back to its message).

Settings come from bertopic_config.py (identical to the grid search).
Columns with sentence text (Document, Representative_Docs) are NOT written,
so the saved tables can be shared without exposing patient messages.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from bertopic_config import (DEFAULT_SEED, EMBEDDINGS_TEMPLATE, MODEL_SPECS_FILE, SENTENCES_FILE,
                             STOPWORDS_FILE, TOKEN_PATTERN, build_model, drop_document_text,
                             load_stopwords, load_unique_sentences, make_vectorizer)

ID_COLUMNS = ("sentence_id", "message_id")


# ========================================================
# Argparse
# ========================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Fit the selected BERTopic models, save base models, reduce "
                    "outliers, and save reduced models with topic/document info.")
    parser.add_argument("--model-name", type=str, default=None,
                        help="Model to run (e.g. robbert, qwen3). Omit to run all models in the specs file.")
    parser.add_argument("--input-data", type=str, default=SENTENCES_FILE,
                        help="CSV with all sentences and the is_duplicate column. Only the unique "
                             "sentences are used, because the embeddings cover only those.")
    parser.add_argument("--text-column", type=str, default="sentence")
    parser.add_argument("--input-embeddings", type=str, default=EMBEDDINGS_TEMPLATE,
                        help="NumPy .npy embeddings, row-aligned with the unique sentences.")
    parser.add_argument("--input-stopwords", type=str, default=STOPWORDS_FILE)
    parser.add_argument("--model-specs-file", type=str, default=MODEL_SPECS_FILE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="UMAP random seed.")
    parser.add_argument("--output-dir", type=str, default="results/{model_name}",
                        help="Output directory; {model_name} is filled in per model.")
    return parser.parse_args()


# ========================================================
# Helpers
# ========================================================
def format_path(template, model_name):
    return template.format(model_name=model_name) if "{model_name}" in template else template


def save_outputs(model, docs, meta, output_dir, model_name, suffix):
    """Save the model, its topic info and the topic of every sentence (without text)."""
    model.save(os.path.join(output_dir, f"{model_name}_model{suffix}"),
               serialization="pytorch", save_ctfidf=True)
    drop_document_text(model.get_topic_info()).to_csv(
        os.path.join(output_dir, f"{model_name}_topic_info{suffix}.csv"), index=False)
    doc_info = drop_document_text(model.get_document_info(docs))
    id_cols = [c for c in ID_COLUMNS if c in meta.columns]
    doc_info = pd.concat([meta[id_cols].reset_index(drop=True), doc_info], axis=1)
    doc_info.to_csv(os.path.join(output_dir, f"{model_name}_document_info{suffix}.csv"), index=False)
    n_outliers = int((doc_info["Topic"] == -1).sum())
    print(f"Saved {suffix.strip('_')} model: {doc_info['Topic'].nunique() - (n_outliers > 0)} topics, "
          f"{n_outliers:,} outliers")


def run_one_model(spec_row, args, sentences_df, docs, stopwords):
    model_name = spec_row["model_name"]
    params = {k: int(spec_row[k]) for k in ("min_cluster_size", "n_components", "n_neighbors")}
    output_dir = format_path(args.output_dir, model_name)
    os.makedirs(output_dir, exist_ok=True)

    embeddings_path = format_path(args.input_embeddings, model_name)
    if not os.path.exists(embeddings_path):
        raise FileNotFoundError(f"Embeddings not found for '{model_name}': {embeddings_path}")
    embeddings = np.load(embeddings_path)
    if len(embeddings) != len(docs):
        raise ValueError(f"{embeddings_path} has {len(embeddings):,} rows but there are "
                         f"{len(docs):,} unique sentences.")

    print("\n" + "=" * 72)
    print(f"Running model: {model_name} | embeddings: {embeddings_path}")
    print(f"Parameters:    {params} | seed {args.seed} | sentences: {len(docs):,}")
    print("=" * 72)

    model = build_model(stopwords=stopwords, seed=args.seed, verbose=True, **params)
    model.fit_transform(docs, embeddings)

    # Save the base model BEFORE outlier reduction, because update_topics mutates the model.
    save_outputs(model, docs, sentences_df, output_dir, model_name, "_base")

    if -1 in model.topics_:
        new_topics = model.reduce_outliers(docs, model.topics_, strategy="embeddings",
                                           embeddings=embeddings)
        model.update_topics(docs, topics=new_topics, vectorizer_model=make_vectorizer(stopwords))
    else:
        print("No outliers to reduce; the reduced model equals the base model.")
    save_outputs(model, docs, sentences_df, output_dir, model_name, "_reduced")

    # Record what this run was based on, for the methods section / reproducibility
    with open(os.path.join(output_dir, f"{model_name}_run_config.json"), "w") as f:
        json.dump({"input_data": args.input_data, "n_sentences": len(docs),
                   "embeddings": embeddings_path, "model_specs_file": args.model_specs_file,
                   **params, "umap_seed": args.seed, "token_pattern": TOKEN_PATTERN,
                   "outlier_reduction": "embeddings"}, f, indent=2)


# ========================================================
# MAIN
# ========================================================
def main():
    args = parse_args()

    specs = pd.read_csv(args.model_specs_file)
    missing = {"model_name", "min_cluster_size", "n_components", "n_neighbors"} - set(specs.columns)
    if missing:
        raise ValueError(f"Model specs file is missing required columns: {sorted(missing)}")
    if args.model_name is not None:
        specs = specs[specs["model_name"] == args.model_name]
        if specs.empty:
            raise ValueError(f"Model '{args.model_name}' not in {args.model_specs_file}.")
    specs = specs.drop_duplicates(subset=["model_name"], keep="first")

    sentences_df, docs = load_unique_sentences(args.input_data, args.text_column)
    print(f"Loaded {len(docs):,} unique sentences from {args.input_data}")
    stopwords = load_stopwords(args.input_stopwords)

    for _, spec_row in specs.iterrows():
        run_one_model(spec_row, args, sentences_df, docs, stopwords)

    print("\n=== Done ===")


if __name__ == "__main__":
    main()
