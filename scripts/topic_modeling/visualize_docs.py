#!/usr/bin/env python3
"""
DataMapPlot of the sentences, before and after hierarchical topic merging.

Both maps use the SAME 2D UMAP layout (computed once from the sentence
embeddings and cached), so every sentence sits at the same position in both
plots and only the topic colors and labels differ.

  before : model after outlier reduction, without merging
           (postprocess_topics.py --results-dir results/robbert --suffix _reduced)
  after  : merged model after outlier reduction
           (postprocess_topics.py --results-dir results/robbert_merged --suffix _merged_reduced)

Labels per version:
  - With a labeled topic file (columns Label = Clinical/Non-Clinical and
    Interpretation_Label, optionally Translation), the top N Clinical (C1..)
    and Non-Clinical (N1..) topics are labeled, as before.
  - Without one (e.g. before labeling), the top N topics are labeled with their
    Dutch top words (T1..).

Excluded topics (e.g. greetings) are given as BASE topic ids (the ids in the
hierarchy tree). They are used as-is for 'before' and mapped to the merged ids
for 'after' via <model>_topic_mapping.csv.
"""
import argparse
import os
from ast import literal_eval

import datamapplot as dmp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from umap import UMAP


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--version", choices=["before", "after", "both"], default="both")
    p.add_argument("--model-name", default="robbert")
    p.add_argument("--input-data", default="data/clustering/sentences_for_topic_modeling.csv")
    p.add_argument("--duplicate-map", default=None,
                   help="No-text alternative to --input-data: CSV with sentence_id, is_duplicate, "
                        "first_sentence_id (export_duplicate_map.py). Points are then matched by id.")
    p.add_argument("--input-embeddings",
                   default="embeddings/topic_modeling/{model_name}_sentences_for_topic_modeling.npy")
    p.add_argument("--umap-cache", default="embeddings/topic_modeling/{model_name}_umap_2d_unique.npy",
                   help="Cached 2D UMAP of the unique sentences (delete it to recompute).")
    p.add_argument("--before-dir", default="results/{model_name}")
    p.add_argument("--after-dir", default="results/robbert_merged")
    p.add_argument("--before-labels", default=None,
                   help="Labeled topic info for 'before' (default: <dir>/<model>_final_topic_info_labeled.csv if it exists).")
    p.add_argument("--after-labels", default=None,
                   help="Labeled topic info for 'after' (default: <dir>/<model>_final_topic_info_labeled.csv if it exists).")
    p.add_argument("--exclude-base-topics", default=None,
                   help="Text file with BASE topic ids to leave out of the ranking, one per line.")
    p.add_argument("--title", action="store_true",
                   help="Add a title and subtitle (default: none; the caption describes the figure).")
    p.add_argument("--centroid-labels", action="store_true",
                   help="Place labels at the mean of the topic's points (datamapplot default). By "
                        "default labels are placed at the medoid, a real point of the topic, so "
                        "that merged topics with distant parts get their label on their points.")
    p.add_argument("--short-labels", default="config/figure_short_labels.json",
                   help="JSON {version: {topic id: short label}} for long labels in the plot.")
    p.add_argument("--n-topics", type=int, default=15,
                   help="Topics labeled per category (Clinical / Non-Clinical), or in total if unlabeled.")
    p.add_argument("--label-source", default="interpretation",
                   choices=["interpretation", "english_top_words", "dutch_top_words"])
    args = p.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, str) and "{model_name}" in value:
            setattr(args, key, value.format(model_name=args.model_name))
    return args


# ============================================================
# 2D layout (shared by both versions)
# ============================================================
def load_layout(args):
    """2D coordinates for the unique sentences (cached) -> lookup sentence -> (x, y)."""
    if args.duplicate_map:
        # the id of the first occurrence plays the role of the text (see coordinates_for)
        sentences = pd.read_csv(args.duplicate_map)
        sentences["is_duplicate"] = sentences["is_duplicate"].astype(str).str.lower().isin(["true", "1"])
        sentences["sentence"] = sentences["first_sentence_id"]
    else:
        sentences = pd.read_csv(args.input_data)
    unique = sentences.loc[~sentences["is_duplicate"].astype(bool), "sentence"].astype(str).tolist()

    if os.path.exists(args.umap_cache):
        reduced = np.load(args.umap_cache)
        print(f"Loaded 2D layout from {args.umap_cache}")
    else:
        embeddings = np.load(args.input_embeddings)
        if len(embeddings) != len(unique):
            raise ValueError(f"{len(embeddings):,} embeddings but {len(unique):,} unique sentences.")
        print("Reducing embeddings to 2D with UMAP (once, then cached)...")
        reduced = UMAP(n_neighbors=10, n_components=2, min_dist=0.0, metric="cosine",
                       random_state=42).fit_transform(embeddings)
        os.makedirs(os.path.dirname(args.umap_cache) or ".", exist_ok=True)
        np.save(args.umap_cache, reduced)
        print(f"Saved 2D layout to {args.umap_cache}")

    if len(reduced) != len(unique):
        raise ValueError(f"Cached layout has {len(reduced):,} rows but there are {len(unique):,} "
                         f"unique sentences: delete {args.umap_cache} to recompute.")
    return dict(zip(unique, reduced))


def coordinates_for(doc_info, layout):
    """Coordinates for every sentence, duplicates included (they share their unique sentence's point)."""
    missing = [s for s in doc_info["sentence"].astype(str) if s not in layout]
    if missing:
        raise KeyError(f"{len(missing)} sentences not in the layout, e.g. {missing[:3]}")
    return np.vstack([layout[s] for s in doc_info["sentence"].astype(str)])


# ============================================================
# Topic selection and labels
# ============================================================
def extract_first_n_words(value, top_n=4):
    words = literal_eval(value) if isinstance(value, str) else list(value)
    unique_words = []
    for word in map(lambda w: str(w).strip(), words):
        if word and word not in unique_words:
            unique_words.append(word)
        if len(unique_words) == top_n:
            break
    return ", ".join(unique_words)


def excluded_topics_for(args, version, directory):
    if not args.exclude_base_topics:
        return set()
    with open(args.exclude_base_topics) as f:
        base = {int(line) for line in f if line.strip().lstrip("-").isdigit()}
    if version == "before":
        return base
    mapping = pd.read_csv(os.path.join(directory, f"{args.model_name}_topic_mapping.csv"))
    members = mapping.groupby("merged_topic")["base_topic"].apply(set)
    excluded = {t for t, m in members.items() if m <= base}         # all members excluded
    partial = {t for t, m in members.items() if m & base and not m <= base}
    if partial:
        print(f"Warning: merged topics {sorted(partial)} contain excluded and non-excluded "
              f"base topics; they are NOT excluded.")
    return excluded


def fast_medoid(points, max_points=1500, seed=0):
    """Medoid (the point with the smallest summed distance to the others) on a random sample of
    at most max_points points; datamapplot's exact medoid is too slow for large topics."""
    pts = np.asarray(points)
    if len(pts) > max_points:
        pts = pts[np.random.default_rng(seed).choice(len(pts), max_points, replace=False)]
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    return pts[d.sum(1).argmin()]


def plot_labels_column(topic_info, label_source):
    if label_source == "interpretation" and "Interpretation_Label" in topic_info.columns:
        return topic_info["Interpretation_Label"].fillna("Unlabelled")
    if label_source == "english_top_words" and "Translation" in topic_info.columns:
        return topic_info["Translation"].apply(extract_first_n_words)
    if label_source != "dutch_top_words":
        print(f"Column for label_source='{label_source}' not found: using Dutch top words.")
    return topic_info["Representation"].apply(extract_first_n_words)


def rank_topics(topic_info, excluded, n_topics, label_source):
    """Topic -> plot label for the selected topics."""
    info = topic_info[(topic_info["Topic"] != -1) & ~topic_info["Topic"].isin(excluded)].copy()
    info["Plot_Label"] = plot_labels_column(info, label_source)
    labeled = "Label" in info.columns and info["Label"].isin(["Clinical", "Non-Clinical"]).any()

    if labeled:
        info["Label"] = info["Label"].astype("string").str.strip()
        info = info[info["Label"].isin(["Clinical", "Non-Clinical"])]
        info = info.sort_values(["Label", "Count", "Topic"], ascending=[True, False, True])
        info["Rank"] = info.groupby("Label").cumcount() + 1
        info["Prefix"] = info["Label"].map({"Clinical": "C", "Non-Clinical": "N"})
    else:
        print("No Clinical/Non-Clinical labels: labeling the largest topics with their top words.")
        info = info.sort_values(["Count", "Topic"], ascending=[False, True])
        info["Rank"] = np.arange(1, len(info) + 1)
        info["Prefix"] = "T"

    selected = info[info["Rank"] <= n_topics]
    print(selected[["Topic", "Prefix", "Rank", "Count", "Plot_Label"]].to_string(index=False))
    return {t: f"{p}{r}: {l}" for t, p, r, l in
            zip(selected["Topic"], selected["Prefix"], selected["Rank"], selected["Plot_Label"])}, labeled


# ============================================================
# Plot one version
# ============================================================
def visualize_version(args, version, layout):
    directory = args.before_dir if version == "before" else args.after_dir
    prefix = os.path.join(directory, args.model_name)
    doc_info = pd.read_csv(f"{prefix}_final_document_info.csv")
    if args.duplicate_map:
        first = pd.read_csv(args.duplicate_map).set_index("sentence_id")["first_sentence_id"]
        doc_info["sentence"] = doc_info["sentence_id"].map(first)
    labels_path = getattr(args, f"{version}_labels") or f"{prefix}_final_topic_info_labeled.csv"
    topic_info = pd.read_csv(labels_path if os.path.exists(labels_path)
                             else f"{prefix}_final_topic_info.csv")
    print(f"\n=== {version} merging: {topic_info['Topic'].ne(-1).sum()} topics, "
          f"{len(doc_info):,} sentences ({directory}) ===")

    excluded = excluded_topics_for(args, version, directory)
    if args.exclude_base_topics and "Greeting_or_Signature" in topic_info.columns:
        # topics labelled as greeting/signature themselves (e.g. merged topics that also contain
        # a base topic that needs review) are left out as well
        social = topic_info.loc[topic_info["Greeting_or_Signature"].astype(str).str.lower()
                                .isin(["yes", "y", "true", "1"]), "Topic"]
        excluded |= set(social.astype(int))
    if excluded:
        print(f"Excluded topics: {sorted(excluded)}")
    topic_label, labeled = rank_topics(topic_info, excluded, args.n_topics, args.label_source)
    if args.short_labels and os.path.exists(args.short_labels):
        import json
        with open(args.short_labels) as f:
            short = {int(k): v for k, v in json.load(f).get(version, {}).items()}
        for t, text in short.items():
            if t in topic_label:
                topic_label[t] = topic_label[t].split(": ", 1)[0] + ": " + text

    coords = coordinates_for(doc_info, layout)
    point_labels = [topic_label.get(t, "Unlabelled") for t in doc_info["Topic"]]
    what = "Clinical and Non-Clinical topics" if labeled else "topics"
    titles = dict(title=f"Top {args.n_topics} {what} identified by {args.model_name.upper()} "
                        f"({version} topic merging)",
                  sub_title="A 2-dimensional data map of sentences from Dutch IBD patient messages") \
        if args.title else {}
    import datamapplot.create_plots as dmp_create
    dmp_create.medoid = fast_medoid
    fig, _ = dmp.create_plot(
        coords, point_labels, marker_type="o", **titles,
        label_over_points=True, dynamic_label_size=True, max_font_size=60, min_font_size=6,
        use_medoids=not args.centroid_labels,
    )
    plot_dir = os.path.join(directory, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    path = os.path.join(plot_dir, f"{args.model_name}_{version}_merging_top_{args.n_topics}_"
                                  f"{args.label_source}_topics_plot.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def main():
    args = parse_args()
    layout = load_layout(args)
    versions = ["before", "after"] if args.version == "both" else [args.version]
    for version in versions:
        visualize_version(args, version, layout)


if __name__ == "__main__":
    main()
