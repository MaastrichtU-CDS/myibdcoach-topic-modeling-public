#!/usr/bin/env python3
"""
Apply the manual merge plan WITHOUT sentence text (outside the secure environment).

hierarchical_merging.py merge needs the sentence text, because BERTopic re-fits the c-TF-IDF
topic words after merging. The topic ASSIGNMENTS do not depend on the text:
  1. base topic -> merged topic (union of the plan's merge_into edges);
  2. merged topics renumbered by size, as BERTopic does (ties: order of pandas value_counts);
  3. merged topic embedding = size-weighted mean of the base topic embeddings (BERTopic
     _create_topic_vectors with mappings);
  4. outliers -> topic with the most similar topic embedding (reduce_outliers, "embeddings").
Checked on the 79-topic plan of 3-4 Dec 2026: identical to hierarchical_merging.py for 100% of
the sentences, before and after outlier reduction (--check).

With --reduced, the model AFTER outlier reassignment is merged (the revision's merged model):
only steps 1-2 apply, as it has no outliers left.

Topic WORDS cannot be re-fitted without text. Name/Representation are carried over: from the
previous merged topic with the same member topics, else from the base (outlier-reduced) model
(single topic), else interleaved from the member topics by size. With --reduced, the previous
merged model is the existing output (--output-dir), if its words were re-fitted with the text
(topic info without a Words_source column); then the topic info and mapping are reproduced
exactly. Rerun
`hierarchical_merging.py merge` in the secure environment (with the sentence text) for the final
model files and topic words; the assignments will be the same.

Writes (same format as hierarchical_merging.py, ids only):
  <out>/robbert_topic_mapping.csv, robbert_document_info_merged[_reduced].csv,
  robbert_topic_info_merged[_reduced].csv
Then: postprocess_topics.py --results-dir results/robbert_merged --suffix _merged_reduced
      --duplicate-map data/annotations/duplicate_map_no_text_msg_ids.csv

  python scripts/topic_modeling/merge_without_text.py [--check]
"""
import argparse
import os
from ast import literal_eval

import numpy as np
import pandas as pd
import torch
from sklearn.metrics.pairwise import cosine_similarity

from hierarchical_merging import merge_groups


def simulate(base_topics, embeddings, topic_embeddings, groups):
    topics = sorted(base_topics.unique())
    if topics[0] != -1:  # model after outlier reassignment: renumbering only
        return (*renumber(base_topics, groups),)
    if len(topics) != len(topic_embeddings):
        raise ValueError("Base topics and topic embeddings do not match (outlier topic first).")
    row = {t: i for i, t in enumerate(topics)}
    sizes = base_topics.value_counts()
    rep = {t: t for t in topics}
    for g in groups:
        for t in g:
            rep[t] = min(g)
    pre = base_topics.map(rep)
    order = list(pre[pre != -1].value_counts().index)
    new = {t: i for i, t in enumerate(order)}
    new[-1] = -1
    merged = pre.map(new).to_numpy()
    centroids = np.zeros((len(order), topic_embeddings.shape[1]))
    for t in order:
        members = [b for b in topics if b != -1 and rep[b] == t]
        centroids[new[t]] = np.average(topic_embeddings[[row[b] for b in members]], axis=0,
                                       weights=[sizes[b] for b in members])
    reduced = merged.copy()
    out = merged == -1
    if out.any():
        reduced[out] = cosine_similarity(embeddings[out], centroids).argmax(1)
    mapping = pd.DataFrame({"base_topic": topics, "merged_topic": [new[rep[t]] for t in topics]})
    return merged, reduced, mapping


def renumber(base_topics, groups):
    """Merge without outliers (model after outlier reassignment): each group takes its smallest
    topic number, then topics are renumbered by size, as BERTopic's merge_topics does."""
    rep = {t: t for t in base_topics.unique()}
    for g in groups:
        for t in g:
            rep[t] = min(g)
    pre = base_topics.map(rep)
    new = {t: i for i, t in enumerate(pre.value_counts().index)}
    merged = pre.map(new).to_numpy()
    topics = sorted(base_topics.unique())
    mapping = pd.DataFrame({"base_topic": topics, "merged_topic": [new[rep[t]] for t in topics]})
    return merged, merged.copy(), mapping


def words_for(mapping, base_info, previous):
    """Name/Representation per merged topic, carried over (see module docstring)."""
    base_rep = base_info.set_index("Topic")["Representation"].map(literal_eval)
    base_cnt = base_info.set_index("Topic")["Count"]
    prev = {}
    if previous is not None:
        pm, pi = previous
        pi = pi.set_index("Topic")
        for t, g in pm[pm["base_topic"] != -1].groupby("merged_topic"):
            prev[frozenset(g["base_topic"])] = pi.loc[t, "Representation"]
    rows = []
    for t, g in mapping[mapping["base_topic"] != -1].groupby("merged_topic"):
        members = sorted(g["base_topic"], key=lambda b: -base_cnt[b])
        key = frozenset(members)
        if key in prev:
            words, source = literal_eval(prev[key]), "previous merged model"
        elif len(members) == 1:
            words, source = base_rep[members[0]], "base model"
        else:
            words, source = [], "interleaved from member topics"
            for i in range(10):
                for b in members:
                    if i < len(base_rep[b]) and base_rep[b][i] not in words:
                        words.append(base_rep[b][i])
            words = words[:10]
        rows.append({"Topic": t, "Name": f"{t}_" + "_".join(words[:4]),
                     "Representation": str(list(words)), "Words_source": source})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plan", default="results/robbert_merged/robbert_merge_plan_manual.csv")
    p.add_argument("--base-doc-info", default="results/robbert/robbert_document_info_base.csv")
    p.add_argument("--base-topic-info", default="results/robbert/robbert_final_topic_info.csv")
    p.add_argument("--topic-embeddings", default="results/robbert/robbert_model_base/topic_embeddings.bin")
    p.add_argument("--embeddings", default="embeddings/topic_modeling/robbert_sentences_for_topic_modeling.npy")
    p.add_argument("--previous-dir", default=None,
                   help="Previous merged model (mapping + topic info) to carry topic words over from.")
    p.add_argument("--output-dir", default="results/robbert_merged")
    p.add_argument("--reduced", action="store_true", default=True,
                   help="(default) Merge the model AFTER outlier reassignment (base = "
                        "*_document_info_reduced.csv; no outliers, so no embeddings needed).")
    p.add_argument("--from-base", dest="reduced", action="store_false",
                   help="Merge the model BEFORE outlier reduction and reassign outliers after "
                        "merging (the previous submission's procedure; needs the embeddings).")
    p.add_argument("--check", action="store_true",
                   help="Only compare with the existing merged document info of the same plan.")
    a = p.parse_args()

    if a.reduced:  # merge the model after outlier reassignment (no embeddings needed)
        a.base_doc_info = a.base_doc_info.replace("_base.csv", "_reduced.csv")
        prev_info = os.path.join(a.output_dir, "robbert_topic_info_merged_reduced.csv")
        refitted = os.path.exists(prev_info) and "Words_source" not in pd.read_csv(prev_info, nrows=0).columns
        a.previous_dir = a.output_dir if refitted else None  # keep words re-fitted with the text
    base = pd.read_csv(a.base_doc_info, usecols=["sentence_id", "message_id", "Topic"])
    emb = te = None
    if not a.reduced:
        emb = np.load(a.embeddings)
        if len(emb) != len(base):
            raise ValueError(f"{len(emb):,} embeddings but {len(base):,} unique sentences.")
        te = torch.load(a.topic_embeddings, weights_only=False)
        te = list(te.values())[0] if isinstance(te, dict) else te
        te = te.detach().cpu().numpy() if hasattr(te, "detach") else np.asarray(te)
    elif (base["Topic"] == -1).any():
        raise ValueError("--reduced expects the document info after outlier reassignment.")

    groups = merge_groups(pd.read_csv(a.plan))
    merged, reduced, mapping = simulate(base["Topic"], emb, te, groups)
    n_topics = lambda s: s[s != -1].nunique()
    print(f"{len(groups)} groups: {n_topics(base['Topic'])} -> {n_topics(mapping['merged_topic'])} topics; "
          f"{int((merged == -1).sum()):,} outliers reassigned")

    if a.check:
        for suffix, mine in (("_merged", merged), ("_merged_reduced", reduced)):
            ref = pd.read_csv(os.path.join(a.output_dir, f"robbert_document_info{suffix}.csv"),
                              usecols=["sentence_id", "Topic"])
            assert (ref["sentence_id"].to_numpy() == base["sentence_id"].to_numpy()).all()
            print(f"{suffix}: identical for {100 * (ref['Topic'].to_numpy() == mine).mean():.2f}%")
        return

    previous = None
    if a.previous_dir:
        pm, pi = (os.path.join(a.previous_dir, f) for f in
                  ("robbert_topic_mapping.csv", "robbert_topic_info_merged_reduced.csv"))
        if os.path.exists(pm) and os.path.exists(pi):
            previous = (pd.read_csv(pm), pd.read_csv(pi))
    words = words_for(mapping, pd.read_csv(a.base_topic_info), previous)
    print(words["Words_source"].value_counts().to_string())
    if (words["Words_source"] == "previous merged model").all() and a.reduced:
        words = words.drop(columns="Words_source")  # all re-fitted: same format as hierarchical_merging.py

    base_names = pd.read_csv(a.base_topic_info).set_index("Topic")["Name"]
    for suffix, topics in (("_merged", merged), ("_merged_reduced", reduced)):
        doc = base[["sentence_id", "message_id"]].assign(Topic=topics)
        doc = doc.merge(words[["Topic", "Name", "Representation"]], on="Topic", how="left")
        doc.to_csv(os.path.join(a.output_dir, f"robbert_document_info{suffix}.csv"), index=False)
        info = doc["Topic"].value_counts().rename("Count").rename_axis("Topic").reset_index() \
            .sort_values("Topic").merge(words, on="Topic", how="left")
        info.loc[info["Topic"] == -1, "Name"] = "-1_outliers"
        info.to_csv(os.path.join(a.output_dir, f"robbert_topic_info{suffix}.csv"), index=False)
    final_names = words.set_index("Topic")["Name"]
    mapping["base_name"] = mapping["base_topic"].map(base_names)
    mapping["merged_name"] = mapping["merged_topic"].map(final_names)
    mapping["merged"] = mapping.groupby("merged_topic")["base_topic"].transform("size") > 1
    mapping.loc[mapping["base_topic"] == -1, "merged"] = False
    mapping.to_csv(os.path.join(a.output_dir, "robbert_topic_mapping.csv"), index=False)
    print(f"Written to {a.output_dir}. Next: postprocess_topics.py --suffix _merged_reduced")


if __name__ == "__main__":
    main()
