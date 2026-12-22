#!/usr/bin/env python3
"""
Hierarchical merging of small topics, in two steps so the hierarchy can be
inspected before anything is merged.

Step 1 - inspect (changes nothing):
    python scripts/topic_modeling/hierarchical_merging.py inspect --min-size 100
  Loads the model after outlier reassignment (--model-version reduced, the default; base = the
  model before outlier reduction, as in the previous submission), builds the topic hierarchy
  and writes:
    <name>_hierarchy.html       interactive dendrogram (open in a browser)
    <name>_topic_tree.txt       the same hierarchy as a text tree
    <name>_hierarchy.csv        all merge steps of the hierarchy
    <name>_merge_plan.csv       one row per topic: size, name, its first merge
                                partner in the hierarchy, similarity, and a
                                PROPOSED 'merge_into' for topics below --min-size
  Edit 'merge_into' in the plan by hand if needed (empty = keep the topic).
  Without the sentence text (--no-text, with --model-version reduced), the hierarchy is
  rebuilt from the saved model's c-TF-IDF (identical tree; node names approximate):
    python scripts/topic_modeling/hierarchical_merging.py inspect --model-version reduced \
        --no-text --min-size 100 --output-dir results/robbert_merged

Step 2 - merge:
    python scripts/topic_modeling/make_merge_plan.py   # writes the manual merge plan
    python scripts/topic_modeling/hierarchical_merging.py merge \
        --plan results/robbert_merged/robbert_merge_plan_manual.csv
  Applies the plan to the base model, then reduces outliers as in
  save_best_models.py (with --model-version reduced: merges the model after outlier
  reassignment, which has no outliers left, so nothing is reassigned), and writes (same format as save_best_models.py, so
  postprocess_topics.py works with --suffix _merged_reduced):
    <name>_model_merged, <name>_topic_info_merged.csv, <name>_document_info_merged.csv
    <name>_model_merged_reduced, ..._merged_reduced.csv (with --model-version reduced there are
        no outliers to reassign, so the model is the same as <name>_model_merged and is
        saved only once; the _merged_reduced csv files are still written)
    <name>_topic_mapping.csv    base topic -> merged topic
    <name>_merge_metrics.csv    topic quality before/after (if --input-tokens)
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd
from bertopic import BERTopic
from sklearn.metrics.pairwise import cosine_similarity

from bertopic_config import (EMBEDDINGS_TEMPLATE, SENTENCES_FILE, STOPWORDS_FILE, TOKENS_FILE,
                             drop_document_text, get_topic_diversity, load_stopwords,
                             make_vectorizer, remove_placeholders)

ID_COLUMNS = ("sentence_id", "message_id")


# ============================================================
# Shared helpers
# ============================================================
def load_data(args):
    """All sentences, and the unique sentences in the order the model was fitted on."""
    all_sentences = pd.read_csv(args.input_data)
    unique = all_sentences[~all_sentences["is_duplicate"].astype(bool)].reset_index(drop=True)
    docs = [remove_placeholders(s) for s in unique["sentence"].fillna("").astype(str)]
    return all_sentences, unique, docs


def load_model(args, n_docs, version="base"):
    path = os.path.join(args.model_dir, f"{args.model_name}_model_{version}")
    model = BERTopic.load(path)
    if n_docs is not None and len(model.topics_) != n_docs:
        raise ValueError(f"Model has {len(model.topics_):,} documents, data has {n_docs:,}.")
    print(f"Loaded {path}: {len(set(model.topics_)) - (-1 in model.topics_)} topics")
    return model


def out_path(args, name):
    return os.path.join(args.output_dir, f"{args.model_name}_{name}")


def topic_sizes(model, unique, all_sentences):
    """Topic sizes in unique sentences and in all sentences (with duplicates)."""
    topic_of_sentence = dict(zip(unique["sentence"], model.topics_))
    all_topics = all_sentences["sentence"].map(topic_of_sentence)
    return (pd.Series(model.topics_).value_counts().rename("size_unique"),
            all_topics.value_counts().rename("size_all"))


# ============================================================
# Step 1: inspect
# ============================================================
def hierarchy_without_text(model):
    """The topic hierarchy of BERTopic.hierarchical_topics() without the sentence text.

    The tree (Ward linkage on 1 - cosine similarity of the topics' c-TF-IDF rows, with
    optimal leaf ordering) depends only on the fitted c-TF-IDF matrix, which is stored in
    the saved model; the text is needed only to name the merged nodes. Rebuilding the base
    model's hierarchy this way reproduced the hierarchy of the previous submission's merge
    (results/hierarchical_merging/robbert_hierarchy.csv in git history; distances identical up to
    2e-16). Node names: the name of the largest topic below the
    node (marked with '~').
    """
    import scipy.cluster.hierarchy as sch
    from bertopic._utils import get_unique_distances, validate_distance_matrix
    emb = model.c_tf_idf_[model._outliers:]
    X = validate_distance_matrix(1 - cosine_similarity(emb), emb.shape[0])
    Z = sch.linkage(X, "ward", optimal_ordering=True)
    if len(Z[:, 2]) != len(np.unique(Z[:, 2])):
        Z[:, 2] = get_unique_distances(Z[:, 2])
    info = model.get_topic_info().set_index("Topic")
    topics = sorted(set(model.topics_) - {-1})
    n = len(topics)
    leaves = {i: [topics[i]] for i in range(n)}
    name = {i: info.at[topics[i], "Name"] for i in range(n)}
    rows = []
    for k, (a, b, dist, _) in enumerate(Z):
        a, b, node = int(a), int(b), n + k
        leaves[node] = sorted(leaves[a] + leaves[b])
        largest = max(leaves[node], key=lambda t: info.at[t, "Count"])
        name[node] = "~" + info.at[largest, "Name"].split("_", 1)[1]
        rows.append({"Parent_ID": str(node), "Parent_Name": name[node], "Topics": leaves[node],
                     "Child_Left_ID": str(a), "Child_Left_Name": name[a],   # str, as BERTopic
                     "Child_Right_ID": str(b), "Child_Right_Name": name[b], "Distance": dist})
    return pd.DataFrame(rows).sort_values("Distance", ascending=False).reset_index(drop=True)


def inspect_hierarchy(args):
    if args.no_text:
        # saved model only: tree from its c-TF-IDF; sizes from the final document info
        model = load_model(args, None, args.model_version)
        unique, all_sentences, docs = None, None, None
        hierarchy = hierarchy_without_text(model)
    else:
        all_sentences, unique, docs = load_data(args)
        model = load_model(args, len(docs), args.model_version)  # fitted vectorizer needed
        hierarchy = model.hierarchical_topics(docs)
    hierarchy.to_csv(out_path(args, "hierarchy.csv"), index=False)
    with open(out_path(args, "topic_tree.txt"), "w", encoding="utf-8") as f:
        f.write(model.get_topic_tree(hierarchy))
    n_topics = len(model.get_topic_info()) - 1
    fig = model.visualize_hierarchy(hierarchical_topics=hierarchy,
                                    height=max(600, 20 * n_topics), width=1200)
    fig.write_html(out_path(args, "hierarchy.html"))
    try:  # static copy for the notebook / supplementary figure (needs kaleido)
        fig.write_image(out_path(args, "hierarchy.png"), scale=2)
    except Exception as e:  # noqa: BLE001
        print(f"Could not write hierarchy.png ({e}); the HTML version was saved.")

    # c-TF-IDF similarity between topics (the hierarchy is built on the same matrix)
    topics = sorted(set(model.topics_) - {-1})
    offset = int(-1 in model.topics_)
    sim = cosine_similarity(model.c_tf_idf_[offset:offset + len(topics)])
    sim = pd.DataFrame(sim, index=topics, columns=topics)

    if args.no_text:
        size_unique = pd.Series(model.topics_).value_counts().rename("size_unique")
        if args.model_version != "reduced":
            raise ValueError("--no-text needs --model-version reduced (sizes with duplicates "
                             "come from the final document info, which is outlier-reduced).")
        doc_info = pd.read_csv(args.document_info, usecols=["Topic"])
        size_all = doc_info["Topic"].value_counts().rename("size_all")
    else:
        size_unique, size_all = topic_sizes(model, unique, all_sentences)
    names = model.get_topic_info().set_index("Topic")["Name"]
    size_col = "size_unique" if args.size_basis == "unique" else "size_all"

    rows = []
    for t in topics:
        # First merge step in the hierarchy that involves this topic
        steps = hierarchy[hierarchy["Topics"].map(lambda ts: t in ts)]
        first = steps.loc[steps["Distance"].idxmin()]
        partner = [p for p in first["Topics"] if p != t]
        best = max(partner, key=lambda p: sim.at[t, p])
        nearest = sim.loc[t].drop(t).idxmax()
        rows.append({
            "topic": t, "name": names[t],
            "size_unique": int(size_unique.get(t, 0)), "size_all": int(size_all.get(t, 0)),
            "hierarchy_partner": " ".join(map(str, partner)),
            "hierarchy_distance": round(float(first["Distance"]), 4),
            "most_similar_in_partner": best,
            "similarity": round(float(sim.at[t, best]), 4),
            "nearest_topic_overall": nearest,
            "nearest_similarity": round(float(sim.at[t, nearest]), 4),
        })
    plan = pd.DataFrame(rows)

    # Proposal: small topics go to their most similar topic within their hierarchy partner
    plan["merge_into"] = pd.NA
    if args.min_size is not None:
        small = plan[size_col] < args.min_size
        if args.min_similarity is not None:
            small &= plan["similarity"] >= args.min_similarity
        plan.loc[small, "merge_into"] = plan.loc[small, "most_similar_in_partner"]
    plan = plan.sort_values(size_col).reset_index(drop=True)
    plan.to_csv(out_path(args, "merge_plan.csv"), index=False)

    print(f"\n{len(topics)} topics. Size ({size_col}) quantiles:")
    print(plan[size_col].describe(percentiles=[.1, .25, .5, .75, .9]).round(0).to_string())
    if args.min_size is not None:
        print(f"\nProposed merges: {plan['merge_into'].notna().sum()} topics below {args.min_size} "
              f"{'(similarity >= ' + str(args.min_similarity) + ')' if args.min_similarity else ''}")
        too_dissimilar = (plan[size_col] < args.min_size) & plan["merge_into"].isna()
        if too_dissimilar.any():
            print(f"Small topics kept because of low similarity: {too_dissimilar.sum()}")
    print(f"\nOpen {out_path(args, 'hierarchy.html')} and review/edit "
          f"{out_path(args, 'merge_plan.csv')} (column merge_into) before running 'merge'.")


# ============================================================
# Step 2: merge
# ============================================================
def merge_groups(plan):
    """Union-find over the merge_into edges -> list of topic groups."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edges = plan.dropna(subset=["merge_into"])
    for t, target in zip(edges["topic"].astype(int), edges["merge_into"].astype(int)):
        if -1 in (t, target):
            raise ValueError("The outlier topic -1 cannot be merged.")
        parent[find(t)] = find(target)
    groups = {}
    for t in list(parent):
        groups.setdefault(find(t), set()).add(t)
    return [sorted(g) for g in groups.values() if len(g) > 1]


def save_outputs(model, docs, meta, args, suffix, save_model=True):
    if save_model:
        model.save(out_path(args, f"model{suffix}"), serialization="pytorch", save_ctfidf=True)
    drop_document_text(model.get_topic_info()).to_csv(out_path(args, f"topic_info{suffix}.csv"),
                                                       index=False)
    doc_info = drop_document_text(model.get_document_info(docs))
    id_cols = [c for c in ID_COLUMNS if c in meta.columns]
    pd.concat([meta[id_cols].reset_index(drop=True), doc_info], axis=1) \
        .to_csv(out_path(args, f"document_info{suffix}.csv"), index=False)


def topic_metrics(model, tokenized_texts, dictionary, label):
    """Same definitions as the grid search (top 10 words, outliers excluded)."""
    from gensim.models.coherencemodel import CoherenceModel
    top_words = [[w for w, _ in words[:10] if w.strip()]
                 for t, words in model.get_topics().items() if t != -1]
    top_words = [w for w in top_words if w]
    diversity = get_topic_diversity(top_words)  # the grid search's own definition
    coherence = {m: CoherenceModel(topics=top_words, texts=tokenized_texts,
                                   dictionary=dictionary, coherence=m).get_coherence()
                 for m in ("c_v", "c_npmi")}
    return {"model": label, "number_of_topics": len(top_words),
            "doc_assignment_pct": float(np.mean(np.array(model.topics_) != -1)),
            "diversity_score": diversity, "c_v_score": coherence["c_v"], "npmi": coherence["c_npmi"]}


def merge(args):
    stopwords = load_stopwords(args.input_stopwords)
    all_sentences, unique, docs = load_data(args)
    model = load_model(args, len(docs), args.model_version)
    # Fresh vectorizer with the fitting settings: merging re-fits it on the merged topics,
    # exactly as merging the in-memory model would (a reloaded one has a frozen vocabulary)
    model.vectorizer_model = make_vectorizer(stopwords)
    embeddings = np.load(args.input_embeddings)
    if len(embeddings) != len(docs):
        raise ValueError(f"{len(embeddings):,} embeddings but {len(docs):,} unique sentences.")

    plan_path = args.plan or out_path(args, "merge_plan.csv")
    groups = merge_groups(pd.read_csv(plan_path))
    if not groups:
        raise ValueError(f"No merges in {plan_path} (column merge_into is empty).")
    print(f"Merging {sum(map(len, groups))} topics into {len(groups)} groups: {groups}")

    metrics = []
    if args.input_tokens and not os.path.exists(args.input_tokens):
        print(f"{args.input_tokens} not found: topic quality before/after merging is not computed.")
        args.input_tokens = None
    if args.input_tokens:
        from gensim.corpora import Dictionary
        with open(args.input_tokens, "rb") as f:
            tokenized_texts = pickle.load(f)
        dictionary = Dictionary(tokenized_texts)
        metrics.append(topic_metrics(model, tokenized_texts, dictionary, "base"))

    base_topics = list(model.topics_)
    base_names = model.get_topic_info().set_index("Topic")["Name"]
    model.merge_topics(docs, groups)
    save_outputs(model, docs, unique, args, "_merged")
    if args.input_tokens:
        metrics.append(topic_metrics(model, tokenized_texts, dictionary, "merged"))

    # base -> merged topic mapping (BERTopic renumbers topics by size after merging)
    mapping = pd.DataFrame({"base_topic": base_topics, "merged_topic": model.topics_}) \
        .groupby("base_topic")["merged_topic"].agg(lambda s: s.unique().tolist())
    if mapping.map(len).max() != 1:
        raise RuntimeError("A base topic was split over several merged topics.")
    mapping = mapping.map(lambda v: v[0]).reset_index()
    mapping["base_name"] = mapping["base_topic"].map(base_names)

    # Outlier reduction, as in save_best_models.py
    had_outliers = -1 in model.topics_
    if had_outliers:
        new_topics = model.reduce_outliers(docs, model.topics_, strategy="embeddings",
                                           embeddings=embeddings)
        model.update_topics(docs, topics=new_topics, vectorizer_model=make_vectorizer(stopwords))
    # without outliers the model is unchanged: model_merged is not saved a second time
    save_outputs(model, docs, unique, args, "_merged_reduced", save_model=had_outliers)
    if args.input_tokens:
        metrics.append(topic_metrics(model, tokenized_texts, dictionary, "merged_reduced"))

    final_info = model.get_topic_info().set_index("Topic")
    mapping["merged_name"] = mapping["merged_topic"].map(final_info["Name"])
    mapping["merged"] = mapping.groupby("merged_topic")["base_topic"].transform("size") > 1
    mapping.to_csv(out_path(args, "topic_mapping.csv"), index=False)

    n_base = len(set(base_topics) - {-1})
    print(f"Topics: {n_base} -> {len(final_info) - (-1 in final_info.index)} "
          f"| outliers after reduction: {(np.array(model.topics_) == -1).sum():,}")
    if metrics:
        metrics = pd.DataFrame(metrics)
        metrics.to_csv(out_path(args, "merge_metrics.csv"), index=False)
        print(metrics.round(4).to_string(index=False))
    print(f"Outputs in {args.output_dir}. Next: postprocess_topics.py --results-dir "
          f"{args.output_dir} --suffix _merged_reduced")


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="step", required=True)
    for name in ("inspect", "merge"):
        p = sub.add_parser(name)
        p.add_argument("--model-name", default="robbert")
        p.add_argument("--model-dir", default="results/{model_name}",
                       help="Directory with <model-name>_model_base from save_best_models.py "
                            "({model_name} is filled in).")
        p.add_argument("--input-data", default=SENTENCES_FILE)
        p.add_argument("--input-stopwords", default=STOPWORDS_FILE)
        p.add_argument("--output-dir", default="results/robbert_merged")
        p.add_argument("--model-version", choices=["base", "reduced"], default="reduced",
                       help="Model to build the hierarchy from / to merge: before (base) or "
                            "after (reduced) outlier reassignment.")
        if name == "inspect":
            p.add_argument("--no-text", action="store_true",
                           help="Build the hierarchy from the saved model's c-TF-IDF without "
                                "the sentence text (node names approximate).")
            p.add_argument("--document-info",
                           default="results/{model_name}/{model_name}_final_document_info.csv",
                           help="With --no-text: topic per sentence incl. duplicates (sizes).")
            p.add_argument("--min-size", type=int, default=None,
                           help="Propose merging topics smaller than this.")
            p.add_argument("--min-similarity", type=float, default=None,
                           help="Only propose a merge if the c-TF-IDF similarity is at least this.")
            p.add_argument("--size-basis", choices=["unique", "all"], default="unique",
                           help="Size in unique sentences (what the model saw) or all sentences.")
        else:
            p.add_argument("--plan", default=None, help="Merge plan CSV (default: from inspect).")
            p.add_argument("--input-embeddings", default=EMBEDDINGS_TEMPLATE)
            p.add_argument("--input-tokens", default=TOKENS_FILE,
                           help="Tokenized sentences (.pkl from tokenize_texts.py) to compute "
                                "coherence/diversity before and after merging.")
    args = parser.parse_args()
    # Fill in {model_name} in path arguments
    for key, value in vars(args).items():
        if isinstance(value, str) and "{model_name}" in value:
            setattr(args, key, value.format(model_name=args.model_name))
    os.makedirs(args.output_dir, exist_ok=True)
    inspect_hierarchy(args) if args.step == "inspect" else merge(args)


if __name__ == "__main__":
    main()