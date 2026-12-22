#!/usr/bin/env python3
"""
Tables for the model comparison (Table 1). No message text needed.

Writes to results/model_comparison/:
  table1_selected_configurations.csv  selected configuration per embedding model
                                      (+ the merged RobBERT model, if available)
  metric_summary_all_configurations.csv  mean, SD, min, max of every metric over all
                                      grid configurations, per model
  coherence_discrimination.csv        how much C_v / NPMI differ between the candidate
                                      configurations that passed the selection filters
                                      (rationale for not ranking on coherence)
  seed_stability_summary.csv          mean +/- SD across seeds, per seed run (processor)

Usage: python scripts/topic_modeling/model_selection_summary.py
"""
import argparse
import glob
import os

import pandas as pd

from rank_models import rank_models

METRICS = ["number_of_topics", "doc_assignment_pct", "diversity_score", "c_v_score", "npmi"]
NAMES = {"robbert": "RobBERT-2022 (Dutch, 119M)", "qwen3": "Qwen3-Embedding-8B (multilingual, 8B)",
         "mpnet": "paraphrase-multilingual-mpnet-base-v2 (multilingual, 278M)",
         "robbert_merged": "RobBERT-2022, after hierarchical merging"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--grid", default="results/model_comparison/model_comparison_revision.csv")
    p.add_argument("--merge-metrics", default="results/robbert_merged/robbert_merge_metrics.csv")
    p.add_argument("--seed-dir", nargs="+",
                   default=["results/seed_stability/intel", "results/seed_stability/amd_seed42",
                            "results/seed_stability/amd_10_seeds"],
                   help="Seed-stability runs (AMD EPYC 7F72 and Intel Xeon Platinum 8360Y).")
    p.add_argument("--output-dir", default="results/model_comparison")
    args = p.parse_args()

    grid = pd.read_csv(args.grid)
    selected, candidates = rank_models(grid)
    cols = ["model_name", "min_cluster_size", "n_components", "n_neighbors", "seed"] + METRICS
    table1 = selected[cols].copy()
    if os.path.exists(args.merge_metrics):
        mm = pd.read_csv(args.merge_metrics).set_index("model")
        if "merged" in mm.index:
            row = mm.loc["merged"].to_dict()
            row.update(model_name="robbert_merged", min_cluster_size=None, n_components=None,
                       n_neighbors=None, seed=42)
            table1 = pd.concat([table1, pd.DataFrame([row])[cols]], ignore_index=True)
    table1.insert(1, "embedding_model", table1["model_name"].map(NAMES))
    table1.to_csv(os.path.join(args.output_dir, "table1_selected_configurations.csv"), index=False)

    summary = grid.groupby("model_name")[METRICS].agg(["mean", "std", "min", "max"]).round(4)
    summary.to_csv(os.path.join(args.output_dir, "metric_summary_all_configurations.csv"))

    disc = candidates.groupby("model_name")[["diversity_score", "c_v_score", "npmi"]] \
        .agg(["min", "max", "std"]).round(4)
    disc.to_csv(os.path.join(args.output_dir, "coherence_discrimination.csv"))

    pd.set_option("display.width", 200)
    print("Table 1 (selected configurations):\n", table1.round(4).to_string(index=False))
    print("\nAll configurations (mean / SD / min / max):\n", summary.T.to_string())
    print("\nCandidates after the assignment and topic-count filters:\n", disc.T.to_string())

    rows = []
    for seed_dir in args.seed_dir:
        run = os.path.basename(os.path.normpath(seed_dir))
        for path in sorted(glob.glob(os.path.join(seed_dir, "*", "*_metrics_per_seed.csv"))):
            m = pd.read_csv(path)
            model = os.path.basename(os.path.dirname(path))
            processor = " / ".join(sorted(m["processor"].dropna().unique())) if "processor" in m else ""
            info = {"run": run, "processor": processor, "model_name": model, "n_seeds": len(m)}
            for metric in [c for c in m.select_dtypes("number").columns if c != "seed"]:
                rows.append({**info, "metric": metric, "mean": m[metric].mean(), "sd": m[metric].std(),
                             "min": m[metric].min(), "max": m[metric].max()})
            pair = path.replace("_metrics_per_seed.csv", "_pairwise_stability.csv")
            if os.path.exists(pair):
                pw = pd.read_csv(pair)
                for metric in [c for c in pw.select_dtypes("number").columns
                               if c not in ("seed_a", "seed_b")]:
                    rows.append({**info, "metric": f"pairwise_{metric}", "mean": pw[metric].mean(),
                                 "sd": pw[metric].std(), "min": pw[metric].min(),
                                 "max": pw[metric].max()})
    if rows:
        seeds = pd.DataFrame(rows)[["run", "processor", "model_name", "metric", "n_seeds",
                                    "mean", "sd", "min", "max"]]
        seeds.to_csv(os.path.join(args.output_dir, "seed_stability_summary.csv"), index=False)
        print("\nSeed stability:\n", seeds.round(4).to_string(index=False))
    else:
        print(f"\nNo seed-stability results in {args.seed_dir} yet.")


if __name__ == "__main__":
    main()
