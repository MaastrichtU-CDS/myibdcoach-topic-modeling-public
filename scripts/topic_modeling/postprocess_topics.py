#!/usr/bin/env python3
"""
Post-process the reduced BERTopic model:
1. Give every duplicate sentence the topic of its unique counterpart, so all
   sentences (with duplicates) have a topic.
2. Recalculate topic counts and frequencies including duplicates, and count
   in how many messages each topic occurs.
3. Save the final document info and topic info.

Uses the CSVs written by save_best_models.py, so the model itself is not loaded.

Outputs <model>_final_document_info.csv / <model>_final_topic_info.csv. With
--suffix _base (model WITH outlier topic -1, for the outlier sensitivity analysis)
they are written as <model>_base_final_*.csv, so the primary files are not overwritten.
"""
import argparse
import os

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-name", default="robbert")
    p.add_argument("--input-data", default="data/clustering/sentences_for_topic_modeling.csv",
                   help="All sentences, with the is_duplicate column.")
    p.add_argument("--results-dir", default="results/robbert",
                   help="Output directory of save_best_models.py (results/<model>) or of "
                        "hierarchical_merging.py (results/robbert_merged).")
    p.add_argument("--suffix", default="_reduced", help="_reduced, _base or _merged_reduced")
    p.add_argument("--duplicate-map", default=None,
                   help="No-text alternative to --input-data: CSV with message_id, sentence_id, "
                        "is_duplicate, first_sentence_id (id-only duplicate map).")
    p.add_argument("--output-tag", default=None,
                   help="Inserted before _final_ in the output names (default: 'base' for --suffix _base).")
    return p.parse_args()


def main():
    args = parse_args()
    prefix = os.path.join(args.results_dir, args.model_name)
    tag = args.output_tag if args.output_tag is not None else ("base" if args.suffix == "_base" else "")
    out_prefix = f"{prefix}_{tag}" if tag else prefix
    if args.duplicate_map:
        sentences = pd.read_csv(args.duplicate_map)
        sentences["is_duplicate"] = sentences["is_duplicate"].astype(str).str.lower().isin(["true", "1"])
        # the first occurrence plays the role of the text: same first occurrence = same sentence
        sentences["sentence"] = sentences["first_sentence_id"]
    else:
        sentences = pd.read_csv(args.input_data)
    doc_info = pd.read_csv(f"{prefix}_document_info{args.suffix}.csv")
    topic_info = pd.read_csv(f"{prefix}_topic_info{args.suffix}.csv")

    # 1. The model was fitted on the unique sentences, in file order
    unique = sentences[~sentences["is_duplicate"].astype(bool)].reset_index(drop=True)
    if len(unique) != len(doc_info) or not unique["sentence_id"].equals(doc_info["sentence_id"]):
        raise ValueError("Document info does not match the unique sentences of the input data.")
    topic_of_sentence = dict(zip(unique["sentence"], doc_info["Topic"]))

    final_docs = sentences.copy()
    final_docs["Topic"] = final_docs["sentence"].map(topic_of_sentence)
    missing = final_docs["Topic"].isna().sum()
    if missing:
        raise ValueError(f"{missing} sentences did not get a topic.")
    final_docs["Topic"] = final_docs["Topic"].astype(int)
    final_docs = final_docs.merge(topic_info[["Topic", "Name"]], on="Topic", how="left")

    # 2. Counts with duplicates and number of messages per topic
    final_topics = topic_info.rename(columns={"Count": "Count_unique"})
    final_topics["Count"] = final_topics["Topic"].map(final_docs["Topic"].value_counts()).fillna(0).astype(int)
    final_topics["Frequency (%)"] = (final_topics["Count"] / final_topics["Count"].sum() * 100).round(2)
    final_topics["Messages"] = final_topics["Topic"].map(
        final_docs.groupby("Topic")["message_id"].nunique()).fillna(0).astype(int)
    first = ["Topic", "Count", "Frequency (%)", "Count_unique", "Messages"]
    final_topics = final_topics[first + [c for c in final_topics.columns if c not in first]] \
        .sort_values("Count", ascending=False).reset_index(drop=True)

    # 3. Save
    # Only ids and topics are saved (no sentence text), so the file can be shared
    keep = [c for c in ("message_id", "sentence_id", "is_duplicate", "Topic", "Name") if c in final_docs.columns]
    assert "sentence" not in keep
    final_docs[keep].to_csv(f"{out_prefix}_final_document_info.csv", index=False)
    final_topics.drop(columns=["Representative_Docs"], errors="ignore") \
        .to_csv(f"{out_prefix}_final_topic_info.csv", index=False)
    print(f"{len(unique):,} unique -> {len(final_docs):,} sentences with a topic, "
          f"{final_docs['message_id'].nunique():,} messages, "
          f"{(final_topics['Topic'] != -1).sum()} topics. Saved to {out_prefix}_final_*.csv")


if __name__ == "__main__":
    main()
