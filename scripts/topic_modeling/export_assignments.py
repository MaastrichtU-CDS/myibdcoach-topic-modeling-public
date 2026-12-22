#!/usr/bin/env python3
"""
Rebuild the per-sentence topic assignments from a SAVED BERTopic model.

The published models (results/*/<model>_model_*/) store the topic of every unique sentence in
topics.json, in the order of the unique sentences of sentences_for_topic_modeling.csv. This
script writes the same <model>_document_info<suffix>.csv that save_best_models.py /
hierarchical_merging.py write when they fit a model, so that all later steps
(postprocess_topics.py, message_analysis.py, evaluate_triage.py, ...) can run on exactly the
topics reported in the paper, on any machine.

Why: UMAP results depend on the processor, so refitting with the same seed on other hardware
gives (somewhat) different topics, and the topic labels would no longer fit. Use
save_best_models.py only if you want to refit and compare (see README).

Only ids and topics are written (no sentence text).

Usage (from the repository root):
  python scripts/topic_modeling/export_assignments.py --model-dir results/robbert/robbert_model_reduced \
      --topic-info results/robbert/robbert_topic_info_reduced.csv \
      --output results/robbert/robbert_document_info_reduced.csv
"""
import argparse
import json

import pandas as pd

from bertopic_config import SENTENCES_FILE


def parse_args():
    p = argparse.ArgumentParser(description="Per-sentence topics from a saved BERTopic model.")
    p.add_argument("--model-dir", required=True, help="Folder of the saved model (with topics.json).")
    p.add_argument("--topic-info", required=True, help="Topic info CSV of the same model (for Name).")
    p.add_argument("--input-data", default=SENTENCES_FILE,
                   help="All sentences with message_id, sentence_id and is_duplicate.")
    p.add_argument("--output", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    with open(f"{args.model_dir}/topics.json") as f:
        topics = json.load(f)["topics"]

    sentences = pd.read_csv(args.input_data, usecols=["message_id", "sentence_id", "is_duplicate"])
    unique = sentences[~sentences["is_duplicate"].astype(bool)].reset_index(drop=True)
    if len(unique) != len(topics):
        raise ValueError(f"{len(topics):,} topics in the model but {len(unique):,} unique sentences "
                         f"in {args.input_data}: not the data the model was fitted on.")

    info = pd.read_csv(args.topic_info)
    doc_info = unique[["sentence_id", "message_id"]].assign(Topic=topics)
    doc_info = doc_info.merge(info[["Topic", "Name"]], on="Topic", how="left", validate="m:1")
    if doc_info["Name"].isna().any():
        raise ValueError("Some topics are not in the topic info file.")
    doc_info.to_csv(args.output, index=False)
    n_topics = doc_info.loc[doc_info["Topic"] != -1, "Topic"].nunique()
    print(f"{len(doc_info):,} sentences, {n_topics} topics, "
          f"{(doc_info['Topic'] == -1).sum():,} outliers -> {args.output}")


if __name__ == "__main__":
    main()
