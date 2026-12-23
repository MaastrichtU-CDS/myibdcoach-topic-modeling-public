#!/usr/bin/env python3
"""
Topic analysis on the sentence and message level (Sections 2.3 / 3.2).

Inputs (no message text needed):
  --document-info  <model>_final_document_info.csv   one row per sentence (duplicates
                                                     included): message_id, sentence_id, Topic
  --topic-labels   <model>_final_topic_info_labeled.csv  Topic, Label, Interpretation_Label,
                                                     Macro_Category, Greeting_or_Signature

Outputs in --output-dir:
  topic_ranking.csv            topics ranked within Clinical (C1, C2, ...) and
                               Non-Clinical (N1, ...) by number of sentences, as in Figure 2
                               (greeting and signature topics excluded from the ranking)
  message_level_topics.csv     per message: topics, labels, message label
                               (Clinical if >= 1 Clinical sentence, else Non-Clinical)
  topic_cooccurrence_pairs.csv pairs of topics in the same message (greeting and signature topics excluded)
  macro_category_summary.csv   sentences and messages per macro category
  workflow_sensitivity.csv     share of exclusively Non-Clinical messages under the
                               scenarios in config/workflow_scenarios.json
  summary.json                 the numbers quoted in the manuscript

Usage (from the repository root), e.g. for the final RobBERT model:
  python scripts/topic_modeling/message_analysis.py \
      --document-info results/robbert/robbert_final_document_info.csv \
      --topic-labels  results/robbert/robbert_final_topic_info_labeled.csv \
      --output-dir    results/robbert/message_analysis
"""
import argparse
import itertools
import json
import os
import re

import numpy as np
import pandas as pd

CLINICAL, NON_CLINICAL = "Clinical", "Non-Clinical"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--document-info", required=True)
    p.add_argument("--topic-labels", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--scenarios", default="config/workflow_scenarios.json")
    p.add_argument("--n-top", type=int, default=15, help="Topics per label in topic_ranking.csv")
    return p.parse_args()


# ============================================================
# Loading
# ============================================================
def load_labels(path):
    labels = pd.read_csv(path)
    labels["Label"] = labels["Label"].astype(str).str.strip()
    bad = set(labels["Label"]) - {CLINICAL, NON_CLINICAL}
    if bad:
        raise ValueError(f"Unexpected labels in {path}: {bad}")
    for col in ("Interpretation_Label", "Macro_Category"):
        if col not in labels.columns:
            labels[col] = ""
        labels[col] = labels[col].fillna("").astype(str)
    social = labels.get("Greeting_or_Signature", pd.Series("no", index=labels.index))
    labels["Greeting_or_Signature"] = social.fillna("no").astype(str).str.lower().isin(["yes", "y", "true", "1"])
    return labels


def merge(doc_info, labels):
    cols = ["Topic", "Label", "Interpretation_Label", "Macro_Category", "Greeting_or_Signature"]
    df = doc_info.merge(labels[cols], on="Topic", how="left")
    unlabeled = df["Label"].isna() & (df["Topic"] != -1)
    if unlabeled.any():
        raise ValueError(f"{unlabeled.sum()} sentences in topics without a label: "
                         f"{sorted(df.loc[unlabeled, 'Topic'].unique())}")
    return df


# ============================================================
# Analyses
# ============================================================
def rank_topics(df, labels, n_top):
    counts = df.groupby("Topic").agg(n_sentences=("Topic", "size"),
                                     n_messages=("message_id", "nunique"))
    ranking = labels.merge(counts, left_on="Topic", right_index=True, how="left")
    ranking["pct_sentences"] = (ranking["n_sentences"] / len(df) * 100).round(2)
    # Greeting and signature topics (greetings, thanks, acknowledgements, sign-offs, sender contact details) stay in the table (and in
    # all totals) but get their own codes G1, G2, ... (listed after C and N) so that the C/N codes rank
    # the other topics.
    ranking["_group"] = np.where(ranking["Greeting_or_Signature"], "G",
                                 ranking["Label"].map({CLINICAL: "C", NON_CLINICAL: "N"}))
    ranking["_order"] = ranking["_group"].map({"C": 0, "N": 1, "G": 2})
    ranking = ranking.sort_values(["_order", "n_sentences", "Topic"], ascending=[True, False, True])
    ranking["Rank"] = ranking.groupby("_group").cumcount() + 1
    ranking["Code"] = ranking["_group"] + ranking["Rank"].astype(str)
    keep = ["Code", "Topic", "Label", "Greeting_or_Signature", "Interpretation_Label", "n_sentences",
            "pct_sentences", "n_messages"]
    top = ranking[(ranking["_group"] != "G") & (ranking["Rank"] <= n_top)]
    return ranking[keep], top[keep]


def message_level(df):
    def label_of(labels):
        return CLINICAL if CLINICAL in set(labels) else NON_CLINICAL

    msg = df.groupby("message_id", sort=False).agg(
        n_sentences=("Topic", "size"),
        n_unique_topics=("Topic", "nunique"),
        topics=("Topic", lambda x: " | ".join(map(str, sorted(set(x))))),
        labels=("Label", lambda x: " | ".join(sorted(set(x.dropna())))),
        message_label=("Label", label_of),
    ).reset_index()
    return msg


def cooccurrence(df, code_of):
    """Topic pairs within messages; greeting and signature topics are left out."""
    content = df[~df["Greeting_or_Signature"]]
    pairs = []
    for _, topics in content.groupby("message_id")["Topic"]:
        pairs.extend(itertools.combinations(sorted(set(topics)), 2))
    if not pairs:
        return pd.DataFrame(columns=["topic_a", "topic_b", "n_messages"])
    out = pd.Series(pairs).value_counts().rename_axis("pair").reset_index(name="n_messages")
    out[["topic_a", "topic_b"]] = pd.DataFrame(out["pair"].tolist(), index=out.index)
    # fixed order: most frequent first, ties by topic number (platform independent)
    out = out.sort_values(["n_messages", "topic_a", "topic_b"], ascending=[False, True, True],
                          kind="mergesort").reset_index(drop=True)
    info = df.drop_duplicates("Topic").set_index("Topic")
    for side in ("a", "b"):
        out[f"code_{side}"] = out[f"topic_{side}"].map(code_of)
        out[f"interpretation_{side}"] = out[f"topic_{side}"].map(info["Interpretation_Label"])
        out[f"label_{side}"] = out[f"topic_{side}"].map(info["Label"])
    return out[["code_a", "topic_a", "interpretation_a", "label_a",
                "code_b", "topic_b", "interpretation_b", "label_b", "n_messages"]]


def macro_summary(df):
    g = df.groupby("Macro_Category")
    out = pd.DataFrame({"n_topics": g["Topic"].nunique(), "n_sentences": g.size(),
                        "n_messages": g["message_id"].nunique()})
    out["pct_sentences"] = (out["n_sentences"] / len(df) * 100).round(1)
    out["pct_messages"] = (out["n_messages"] / df["message_id"].nunique() * 100).round(1)
    labels = df.groupby("Macro_Category")["Label"].agg(lambda x: " / ".join(sorted(set(x))))
    out["labels"] = labels
    return out.sort_values("n_sentences", ascending=False).reset_index()


def select_topics(labels, rule):
    sel = pd.Series(True, index=labels.index)
    if "topics" in rule:
        sel &= labels["Topic"].isin(rule["topics"])
    if "interpretation_regex" in rule:
        sel &= labels["Interpretation_Label"].str.contains(rule["interpretation_regex"],
                                                           flags=re.IGNORECASE, regex=True)
    if "from_label" in rule:
        sel &= labels["Label"] == rule["from_label"]
    if "macro_category" in rule:
        sel &= labels["Macro_Category"] == rule["macro_category"]
    return labels.loc[sel, "Topic"].tolist()


def share_non_clinical(df):
    msg_label = df.groupby("message_id")["Label"].agg(
        lambda x: CLINICAL if CLINICAL in set(x) else NON_CLINICAL)
    n = int((msg_label == NON_CLINICAL).sum())
    return n, len(msg_label)


def workflow_sensitivity(df, labels, scenarios_path):
    rows = []
    n, total = share_non_clinical(df)
    rows.append({"scenario": "primary", "description": "Labels as assigned",
                 "relabeled_topics": "", "n_exclusively_non_clinical": n,
                 "n_messages": total, "pct_exclusively_non_clinical": round(100 * n / total, 1)})
    if not os.path.exists(scenarios_path):
        return pd.DataFrame(rows)
    with open(scenarios_path) as f:
        scenarios = json.load(f)["scenarios"]
    for name, sc in scenarios.items():
        new_label = labels.set_index("Topic")["Label"].copy()
        changed = []
        for rule in sc["relabel"]:
            topics = select_topics(labels, rule)
            new_label.loc[topics] = rule["to"]
            changed += [f"{t}->{rule['to'][0]}" for t in topics]
        d = df.assign(Label=df["Topic"].map(new_label))
        n, total = share_non_clinical(d)
        rows.append({"scenario": name, "description": sc.get("description", ""),
                     "relabeled_topics": " ".join(changed), "n_exclusively_non_clinical": n,
                     "n_messages": total, "pct_exclusively_non_clinical": round(100 * n / total, 1)})
        interp = labels.set_index("Topic")["Interpretation_Label"]
        print(f"Scenario '{name}': relabeled topics "
              f"{[(int(c.split('->')[0]), interp.get(int(c.split('->')[0]), '')) for c in changed]}")
    return pd.DataFrame(rows)


# ============================================================
# Main
# ============================================================
def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    doc_info = pd.read_csv(args.document_info, usecols=lambda c: c in {"message_id", "sentence_id", "Topic"})
    if (doc_info["Topic"] == -1).any():
        raise ValueError("Outlier topic -1 present: use the outlier-reduced (final) document info.")
    labels = load_labels(args.topic_labels)
    df = merge(doc_info, labels)

    ranking_all, ranking_top = rank_topics(df, labels, args.n_top)
    ranking_all.to_csv(os.path.join(args.output_dir, "topic_ranking.csv"), index=False)
    code_of = dict(zip(ranking_all["Topic"], ranking_all["Code"]))

    msg = message_level(df)
    msg.to_csv(os.path.join(args.output_dir, "message_level_topics.csv"), index=False)
    pairs = cooccurrence(df, code_of)
    pairs.to_csv(os.path.join(args.output_dir, "topic_cooccurrence_pairs.csv"), index=False)
    macro = macro_summary(df)
    macro.to_csv(os.path.join(args.output_dir, "macro_category_summary.csv"), index=False)
    sens = workflow_sensitivity(df, labels, args.scenarios)
    sens.to_csv(os.path.join(args.output_dir, "workflow_sensitivity.csv"), index=False)

    n_nc = int((msg["message_label"] == NON_CLINICAL).sum())
    per_msg = df.groupby("message_id")
    n_sent = per_msg.size()
    only_greet = per_msg["Greeting_or_Signature"].all()   # all sentences in greeting/signature topics
    summary = {
        "n_sentences": int(len(df)),
        "n_messages": int(len(msg)),
        "n_topics": int(labels["Topic"].nunique()),
        "n_topics_clinical": int((labels["Label"] == CLINICAL).sum()),
        "n_topics_non_clinical": int((labels["Label"] == NON_CLINICAL).sum()),
        "n_topics_greeting_or_signature": int(labels["Greeting_or_Signature"].sum()),
        "pct_sentences_clinical": round(100 * float((df["Label"] == CLINICAL).mean()), 1),
        "topics_per_message_mean": round(float(msg["n_unique_topics"].mean()), 2),
        "topics_per_message_median": float(msg["n_unique_topics"].median()),
        "topics_per_message_max": int(msg["n_unique_topics"].max()),
        "sentences_per_message_mean": round(float(n_sent.mean()), 2),
        "sentences_per_message_median": float(n_sent.median()),
        "sentences_per_message_max": int(n_sent.max()),
        "n_messages_only_greeting_or_signature": int(only_greet.sum()),
        "pct_messages_only_greeting_or_signature": round(100 * float(only_greet.mean()), 1),
        "n_messages_exclusively_non_clinical": n_nc,
        "pct_messages_exclusively_non_clinical": round(100 * n_nc / len(msg), 1),
        "scenarios": {r["scenario"]: r["pct_exclusively_non_clinical"] for _, r in sens.iterrows()},
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    pd.set_option("display.width", 200)
    print(json.dumps(summary, indent=2))
    print("\nTop topics per label:\n", ranking_top.to_string(index=False))
    print("\nTop 10 co-occurring pairs:\n", pairs.head(10).to_string(index=False))
    print(f"\nSaved outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
