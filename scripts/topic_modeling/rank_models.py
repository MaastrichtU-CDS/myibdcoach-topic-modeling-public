#!/usr/bin/env python3
"""
Select one BERTopic configuration per embedding model from the grid search.

Pre-specified selection procedure (Section 2.2 / Appendix A):
  1. Document assignment: keep configurations in the top 20% of the document
     assignment rate (share of sentences not classified as outliers), per model.
  2. Number of topics: keep configurations whose number of topics lies within
     the interquartile range (IQR) of the number of topics across ALL
     configurations of all models (pooled), to exclude implausibly few/many topics.
  3. Rank the remaining configurations by topic diversity and select the highest.
Steps 1 and 2 are independent filters, so their order does not matter.

C_v and NPMI coherence are reported but not used for ranking (see manuscript,
Section 2.2 and Appendix A.2).

Usage (from the repository root):
  python scripts/topic_modeling/rank_models.py
"""
import argparse
import os

import pandas as pd

METRIC_COLUMNS = {"diversity": "diversity_score", "cv": "c_v_score", "npmi": "npmi"}


def rank_models(df, metric="diversity", assignment_quantile=0.80, verbose=False):
    """Best configuration per model according to the selection procedure above."""
    metric = metric.lower()
    if metric not in METRIC_COLUMNS:
        raise ValueError(f"metric must be one of {list(METRIC_COLUMNS)}, got '{metric}'")
    metric_col = METRIC_COLUMNS[metric]
    df = df.copy()

    # 1. Top 20% document assignment, per model
    thresholds = df.groupby("model_name")["doc_assignment_pct"].quantile(assignment_quantile)
    df["doc_assignment_threshold"] = df["model_name"].map(thresholds)
    step1 = df[df["doc_assignment_pct"] >= df["doc_assignment_threshold"]]

    # 2. Number of topics within the pooled IQR
    q1, q3 = df["number_of_topics"].quantile([0.25, 0.75])
    step2 = step1[step1["number_of_topics"].between(q1, q3)]

    if verbose:
        print(f"Configurations per model: {df.groupby('model_name').size().to_dict()}")
        print(f"Step 1 (assignment >= {assignment_quantile:.0%} quantile per model "
              f"{thresholds.round(4).to_dict()}): {step1.groupby('model_name').size().to_dict()}")
        print(f"Step 2 (number of topics in pooled IQR [{q1:g}, {q3:g}]): "
              f"{step2.groupby('model_name').size().to_dict()}")

    # 3. Highest ranking metric per model
    ranked = (step2.sort_values(["model_name", metric_col], ascending=[True, False])
                   .groupby("model_name").head(1)
                   .sort_values(metric_col, ascending=False)
                   .drop(columns=["doc_assignment_threshold"]))
    return ranked.reset_index(drop=True), step2


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", default="results/model_comparison/model_comparison_revision.csv")
    p.add_argument("--output", default="results/model_comparison/top_ranked_models.csv")
    p.add_argument("--candidates-output",
                   default="results/model_comparison/candidate_configurations.csv",
                   help="All configurations that passed steps 1 and 2.")
    p.add_argument("--metric", default="diversity", choices=list(METRIC_COLUMNS))
    args = p.parse_args()

    df = pd.read_csv(args.input)
    ranked, candidates = rank_models(df, metric=args.metric, verbose=True)
    ranked = ranked.drop(columns=["run_id"], errors="ignore")
    ranked = ranked[["model_name"] + [c for c in ranked.columns if c != "model_name"]]

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    ranked.to_csv(args.output, index=False)
    candidates.drop(columns=["doc_assignment_threshold"], errors="ignore") \
        .sort_values(["model_name", METRIC_COLUMNS[args.metric]], ascending=[True, False]) \
        .to_csv(args.candidates_output, index=False)
    print(f"\nSelected configuration per model (ranked by {args.metric}):")
    print(ranked.to_string(index=False))
    print(f"Saved {args.output} and {args.candidates_output}")


if __name__ == "__main__":
    main()
