#!/usr/bin/env python3
"""
Plot how the grid-search metrics change with each BERTopic hyperparameter.

  plot_per_model()          one 3x4 figure per embedding model: C_V, topic
                            diversity, assignment rate and NPMI against
                            min_cluster_size, n_components and n_neighbors
  plot_average_trends_all() mean of each metric per parameter value, all models
                            in one figure per parameter

Input: results/model_comparison/model_comparison_revision.csv
       (combine_checkpoint_results.py).
Usage: python scripts/topic_modeling/plot_trends.py   (defaults: the file above and
       results/model_comparison/{plots_per_model,plots_comparison_model_average})
"""

import argparse
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Display names (C_V written as in Roeder et al. 2015)
DISPLAY_NAMES = {
    "c_v_score": r"$C_V$ coherence",
    "diversity_score": "Topic diversity",
    "doc_assignment_pct": "Assignment rate (%)",
    "number_of_topics": "Number of topics",
    "npmi": "NPMI",
    "min_cluster_size": "HDBSCAN min_cluster_size",
    "n_components": "UMAP n_components",
    "n_neighbors": "UMAP n_neighbors",
}
MODEL_NAMES = {"robbert": "RobBERT", "qwen3": "Qwen3", "mpnet": "mpnet"}

# Parameters and metrics
PARAMETERS = ["min_cluster_size", "n_components", "n_neighbors"]
METRICS = ["c_v_score", "diversity_score", "doc_assignment_pct", "npmi"]

# Model colors
MODEL_COLORS = {
    "mpnet": "crimson",
    "robbert": "darkcyan",
    "qwen3": "orchid",
}


def check_columns(df):
    required = set(["model_name", "number_of_topics"] + PARAMETERS + METRICS)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def as_plotted(df):
    """Assignment rate is stored as a fraction; plot it as a percentage."""
    df = df.copy()
    df["doc_assignment_pct"] = 100 * df["doc_assignment_pct"]
    return df


# =============================================
# Per-model plot (Appendix Figure A2)
# =============================================

def plot_per_model(df, model_name, outdir):
    """One row per parameter, one column per metric. Points are configurations; thin lines
    join configurations that differ only in the parameter on the x-axis; the dashed line is
    the mean per parameter value."""
    df_model = df[df["model_name"] == model_name].copy()
    check_columns(df_model)
    main_color = MODEL_COLORS.get(model_name, "steelblue")

    fig, axes = plt.subplots(nrows=3, ncols=4, figsize=(24, 18))
    for r, parameter in enumerate(PARAMETERS):
        group_params = [p for p in PARAMETERS if p != parameter]
        for c, metric in enumerate(METRICS):
            ax = axes[r][c]
            ax.scatter(df_model[parameter], df_model[metric], color=main_color, alpha=0.4)
            for _, group in df_model.groupby(group_params):
                g = group.sort_values(parameter)
                ax.plot(g[parameter], g[metric], color=main_color, alpha=0.2, linewidth=1)
            mean_all = df_model.groupby(parameter)[metric].mean().sort_index()
            ax.plot(mean_all.index, mean_all.values, color=main_color, linestyle="--", marker="o")
            ax.set_xticks(sorted(df_model[parameter].unique()))
            ax.set_title(f"{DISPLAY_NAMES[metric]} vs {DISPLAY_NAMES[parameter]}", fontsize=13)
            ax.set_xlabel(DISPLAY_NAMES[parameter])
            ax.set_ylabel(DISPLAY_NAMES[metric])
            ax.grid(True)

    handles = [
        Line2D([], [], color=main_color, marker="o", linestyle="", alpha=0.4,
               label="One configuration"),
        Line2D([], [], color=main_color, alpha=0.4, linewidth=1,
               label="Configurations that differ only in the parameter on the x-axis"),
        Line2D([], [], color=main_color, linestyle="--", marker="o",
               label="Mean per parameter value"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=13,
               bbox_to_anchor=(0.5, 0.965), frameon=False)
    fig.suptitle(f"{MODEL_NAMES.get(model_name, model_name)}: grid-search measures per hyperparameter",
                 fontsize=20, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(outdir, f"trends_{model_name}.png"), dpi=150)
    plt.close()


# =============================================
# Mean per parameter value, both models (Appendix Figure A3)
# =============================================

def plot_average_trends_all(df, outdir):
    metrics = ["c_v_score", "diversity_score", "doc_assignment_pct", "number_of_topics", "npmi"]
    ylims = {m: (df[m].min(), df[m].max()) for m in metrics}
    for parameter in PARAMETERS:
        fig, axes = plt.subplots(nrows=1, ncols=len(metrics), figsize=(30, 6.5))
        handles = []
        for model_name in df["model_name"].unique():
            means = df[df["model_name"] == model_name].groupby(parameter)[metrics].mean().sort_index()
            for i, metric in enumerate(metrics):
                line, = axes[i].plot(means.index, means[metric], marker="o", linewidth=2, alpha=0.9,
                                     color=MODEL_COLORS.get(model_name, "black"),
                                     label=MODEL_NAMES.get(model_name, model_name))
            handles.append(line)
        for i, metric in enumerate(metrics):
            ax = axes[i]
            ax.set_title(DISPLAY_NAMES[metric], fontsize=15)
            ax.set_xlabel(DISPLAY_NAMES[parameter], fontsize=12)
            ax.set_ylabel(DISPLAY_NAMES[metric], fontsize=12)
            ax.set_ylim(*ylims[metric])
            ax.set_xticks(sorted(df[parameter].unique()))
            ax.grid(True)
        fig.legend(handles=handles, loc="upper right", ncol=len(handles), fontsize=14,
                   bbox_to_anchor=(0.995, 0.99), frameon=False)
        fig.suptitle(f"Mean of each measure per value of {DISPLAY_NAMES[parameter]}",
                     fontsize=18, x=0.01, ha="left", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.9])
        plt.savefig(os.path.join(outdir, f"average_trends_{parameter}.png"), dpi=150)
        plt.close()

# =============================================
# Main
# =============================================

def main():
    parser = argparse.ArgumentParser(description="Model trend plotter.")
    parser.add_argument("--input", default="results/model_comparison/model_comparison_revision.csv",
                        help="Grid-search results")
    parser.add_argument("--outdir", default="results/model_comparison",
                        help="Plots go to <outdir>/plots_per_model and <outdir>/plots_comparison_model_average")
    args = parser.parse_args()

    per_model = os.path.join(args.outdir, "plots_per_model")
    average = os.path.join(args.outdir, "plots_comparison_model_average")
    os.makedirs(per_model, exist_ok=True)
    os.makedirs(average, exist_ok=True)
    df = as_plotted(pd.read_csv(args.input))

    for model_name in df["model_name"].unique():
        plot_per_model(df, model_name, per_model)

    plot_average_trends_all(df, average)

if __name__ == "__main__":
    main()
