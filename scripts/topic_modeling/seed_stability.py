#!/usr/bin/env python3
"""
Seed stability of the selected configuration (Supplementary Table S2).

Refits the clustering part of BERTopic with 10 UMAP seeds (42 = primary analysis, 1-9), with the
embeddings and all other settings fixed. With pre-computed embeddings and nr_topics=None, BERTopic's
topic assignments come only from these steps (c-TF-IDF only produces the topic words), so the
sentence text is not needed:

  UMAP(n_neighbors, n_components, min_dist=0, metric="cosine", random_state=seed),
     fit() then transform(), as BERTopic does
  -> HDBSCAN(min_cluster_size, metric="euclidean", cluster_selection_method="eom")
  -> topics renumbered by size (-1 = outlier)
  -> outlier reassignment (strategy="embeddings"): every outlier goes to the topic whose mean
     embedding is most cosine-similar.

Outputs in <output-dir>/<model>/ (tag = <model>_mcs<..>_nc<..>_nn<..>):
  <tag>_metrics_per_seed.csv     number of topics, assignment rate before outlier reassignment,
                                 ARI/NMI with the primary model, processor, host (Table S2a)
  <tag>_pairwise_stability.csv   ARI/NMI between every pair of seeds: all sentences, sentences
                                 that are non-outliers in both runs, and after outlier
                                 reassignment                                    (Table S2b)
  <tag>_reproduction_check.txt   seed 42 refitted here vs the saved primary model
  <tag>_seed<seed>_topics*.npy   topic per unique sentence (not versioned)

Note: UMAP's results depend on the processor type, and for Qwen3 also on the number of threads.
Seed 42 reproduces the primary models exactly on the same type of hardware with the same threads
(Intel Xeon Platinum 8360Y, 4 threads: ARI 1.0); a refit of seed 42 on AMD EPYC 7F72 gave an
ARI with the primary model of 0.65 for RobBERT and 0.78 for Qwen3 (seeds 1-9 on Intel:
0.69-0.77 and 0.67-0.79). Tables S2a/S2b report the 10 seeds on Intel
(results/seed_stability/intel/, run with --n-jobs 1 and 4 threads as the primary fits) and seed
42 on AMD (results/seed_stability/amd_seed42/); see results/seed_stability/README.md.
The processor and host of every run are written to <tag>_metrics_per_seed.csv.

Usage (needs results/<model>/<model>_document_info_{base,reduced}.csv, see README):
  python scripts/topic_modeling/seed_stability.py --model-name robbert --n-jobs 10
  python scripts/topic_modeling/seed_stability.py --model-name qwen3   --n-jobs 5
"""
import argparse
import itertools
import json
import os
import socket

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import normalized_mutual_info_score as nmi
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def parse_args():
    p = argparse.ArgumentParser(description="Seed stability from the embeddings only.")
    p.add_argument("--model-name", required=True)
    p.add_argument("--run-config", default="results/{m}/{m}_run_config.json",
                   help="Selected configuration (min_cluster_size, n_components, n_neighbors).")
    p.add_argument("--embeddings", default="embeddings/topic_modeling/{m}_sentences_for_topic_modeling.npy")
    p.add_argument("--primary-base", default="results/{m}/{m}_document_info_base.csv")
    p.add_argument("--primary-reduced", default="results/{m}/{m}_document_info_reduced.csv")
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS,
                   help="UMAP seeds; the first is the primary analysis seed.")
    p.add_argument("--n-jobs", type=int, default=10)
    p.add_argument("--output-dir", default="results/seed_stability/intel")
    a = p.parse_args()
    for k in ("run_config", "embeddings", "primary_base", "primary_reduced"):
        setattr(a, k, getattr(a, k).format(m=a.model_name))
    return a


def sort_by_size(labels):
    """Renumber clusters 0..k-1 by decreasing size (BERTopic convention); -1 stays -1."""
    s = pd.Series(labels)
    order = s[s != -1].value_counts().index  # ties: order of first appearance is not guaranteed
    mapping = {old: new for new, old in enumerate(order)}
    mapping[-1] = -1
    return s.map(mapping).to_numpy()


def reduce_outliers(topics, embeddings):
    topics = topics.copy()
    ids = np.unique(topics[topics != -1])
    centroids = np.vstack([embeddings[topics == t].mean(axis=0) for t in ids])
    out = topics == -1
    if out.any():
        sim = cosine_similarity(embeddings[out], centroids)
        sim[sim < 0] = 0
        topics[out] = np.where(sim.sum(axis=1) > 0, ids[sim.argmax(axis=1)], -1)
    return topics


def run_seed(seed, emb_path, cfg, prefix=None):
    """Fit one seed; with `prefix`, reuse saved results and save new ones (resumable)."""
    if prefix and os.path.exists(f"{prefix}_seed{seed}_topics_reduced.npy"):
        return (seed, np.load(f"{prefix}_seed{seed}_topics.npy"),
                np.load(f"{prefix}_seed{seed}_topics_reduced.npy"))
    from hdbscan import HDBSCAN
    from umap import UMAP
    emb = np.load(emb_path, mmap_mode="r")
    emb = np.asarray(emb, dtype=np.float32)
    umap = UMAP(n_neighbors=cfg["n_neighbors"], n_components=cfg["n_components"], min_dist=0.0,
                metric="cosine", random_state=seed)
    # BERTopic (_reduce_dimensionality) calls fit() and then transform() on the same data,
    # which gives different coordinates than fit_transform(); do the same.
    umap.fit(emb)
    red = np.nan_to_num(umap.transform(emb))
    labels = HDBSCAN(min_cluster_size=cfg["min_cluster_size"], metric="euclidean",
                     cluster_selection_method="eom", prediction_data=False).fit(red).labels_
    topics = sort_by_size(labels)
    reduced = reduce_outliers(topics, emb)
    if prefix:
        np.save(f"{prefix}_seed{seed}_topics.npy", topics)
        np.save(f"{prefix}_seed{seed}_topics_reduced.npy", reduced)
    return seed, topics, reduced


def processor_name():
    """CPU model of this machine (UMAP results depend on the processor type)."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform
    return platform.processor() or platform.machine()


def main():
    a = parse_args()
    with open(a.run_config) as f:
        rc = json.load(f)
    cfg = {k: int(rc[k]) for k in ("min_cluster_size", "n_components", "n_neighbors")}
    tag = f"{a.model_name}_mcs{cfg['min_cluster_size']}_nc{cfg['n_components']}_nn{cfg['n_neighbors']}"
    out_dir = os.path.join(a.output_dir, a.model_name)
    os.makedirs(out_dir, exist_ok=True)
    base = pd.read_csv(a.primary_base, usecols=["sentence_id", "Topic"])["Topic"].to_numpy()
    reduced = pd.read_csv(a.primary_reduced, usecols=["sentence_id", "Topic"])["Topic"].to_numpy()
    print(f"{a.model_name}: {cfg} | seeds {a.seeds}", flush=True)

    outputs = Parallel(n_jobs=a.n_jobs, backend="loky", verbose=5)(
        delayed(run_seed)(s, a.embeddings, cfg, os.path.join(out_dir, tag)) for s in a.seeds)
    if len(outputs[0][1]) != len(base):
        raise ValueError("Number of embeddings differs from the saved primary model.")

    runs, rows = {}, []
    for seed, t, r in outputs:
        runs[seed] = (t, r)
        np.save(os.path.join(out_dir, f"{tag}_seed{seed}_topics.npy"), t)
        np.save(os.path.join(out_dir, f"{tag}_seed{seed}_topics_reduced.npy"), r)
        rows.append(dict(seed=seed, number_of_topics=len(set(t) - {-1}),
                         doc_assignment_pct=float((t != -1).mean()),
                         ari_vs_primary_model=ari(base, t), nmi_vs_primary_model=nmi(base, t),
                         ari_vs_primary_model_reduced=ari(reduced, r),
                         nmi_vs_primary_model_reduced=nmi(reduced, r),
                         processor=processor_name(), host=socket.gethostname().split(".")[0]))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(os.path.join(out_dir, f"{tag}_metrics_per_seed.csv"), index=False)
    print(metrics.round(4).to_string(index=False))

    pairs = []
    for (s1, (t1, r1)), (s2, (t2, r2)) in itertools.combinations(runs.items(), 2):
        both = (t1 != -1) & (t2 != -1)
        pairs.append(dict(seed_a=s1, seed_b=s2, ari_all=ari(t1, t2), nmi_all=nmi(t1, t2),
                          ari_non_outlier=ari(t1[both], t2[both]),
                          nmi_non_outlier=nmi(t1[both], t2[both]),
                          ari_reduced=ari(r1, r2), nmi_reduced=nmi(r1, r2)))
    pairs = pd.DataFrame(pairs, columns=["seed_a", "seed_b", "ari_all", "nmi_all",
                                         "ari_non_outlier", "nmi_non_outlier", "ari_reduced",
                                         "nmi_reduced"])
    pairs.to_csv(os.path.join(out_dir, f"{tag}_pairwise_stability.csv"), index=False)
    print("\nPairwise (mean, SD, min, max):")
    print(pairs.drop(columns=["seed_a", "seed_b"]).agg(["mean", "std", "min", "max"]).T.round(4))

    p = a.seeds[0]
    t, r = runs[p]
    msg = (f"Seed {p} refitted here vs the saved primary model: ARI {ari(base, t):.4f} before and "
           f"{ari(reduced, r):.4f} after outlier reduction ({len(set(t) - {-1})} vs "
           f"{len(set(base) - {-1})} topics). ARI < 1 means UMAP did not reproduce the primary fit "
           "on this machine (UMAP results depend on the processor and library versions).")
    print("\n" + msg)
    with open(os.path.join(out_dir, f"{tag}_reproduction_check.txt"), "w") as f:
        f.write(msg + "\n")


if __name__ == "__main__":
    main()
