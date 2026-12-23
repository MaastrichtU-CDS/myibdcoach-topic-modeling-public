#!/usr/bin/env python3
"""
Details of the validation that are reported in the text (Results 3.2-3.3, Discussion,
Appendix E), as aggregate files. Run after evaluate_triage.py.

Inputs (from the repository root)
  results/validation/robbert_sentence_predictions.csv     evaluate_triage.py (not shared)
  results/validation/robbert_message_false_negatives.csv  evaluate_triage.py (not shared)
  data/annotations/message_reference_current_ids.csv      message reference (2,321 messages)
  results/<model>/<model>_final_document_info.csv          topic of every sentence (robbert, merged)
  results/<model>/<model>_final_topic_info_labeled.csv     labels
  results/robbert/message_analysis/topic_ranking.csv       codes C1.., N1..

Outputs (aggregate, shared)
  results/validation/robbert_reference_by_topic.csv
      per RobBERT topic: reference sentences in the topic and the share annotated Clinical
      (with 95% Wilson CI), e.g. N1 and N2 in Section 3.3
  results/validation/robbert_missed_messages_by_topic.csv
      per RobBERT topic: in how many missed messages (reference Clinical, model Non-Clinical)
      it occurs
  results/validation/validation_details.json
      the missed messages (number; with N1, N2, either, both) and the messages of the reference
      set whose prediction changes between the 151 and the 80 merged topics (Appendix E), with
      the merged groups of topics 8 and 87 that cause most of the changes

Usage:
  python scripts/topic_modeling/validation_details.py
"""
import json
import os

import numpy as np
import pandas as pd

R, V = "results", "results/validation"
MERGED = f"{R}/robbert_merged"
REFERENCE = "data/annotations/message_reference_current_ids.csv"


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def message_prediction(doc_path, label_path):
    """Clinical (True) if at least one sentence of the message is in a Clinical topic."""
    doc = pd.read_csv(doc_path, usecols=["message_id", "Topic"])
    lab = pd.read_csv(label_path).set_index("Topic")["Label"]
    return doc.assign(c=doc["Topic"].map(lab).eq("Clinical")).groupby("message_id")["c"].max()


def main():
    ranking = pd.read_csv(f"{R}/robbert/message_analysis/topic_ranking.csv").set_index("Topic")
    labels = pd.read_csv(f"{R}/robbert/robbert_final_topic_info_labeled.csv").set_index("Topic")
    code = ranking["Code"]

    # 1. Reference sentences per topic
    pred = pd.read_csv(f"{V}/robbert_sentence_predictions.csv")
    g = pred.groupby("Topic")["truth"].agg(["size", "sum"]).rename(
        columns={"size": "n_reference_sentences", "sum": "n_clinical"})
    g["pct_clinical"] = (100 * g["n_clinical"] / g["n_reference_sentences"]).round(1)
    ci = [wilson(k, n) for k, n in zip(g["n_clinical"], g["n_reference_sentences"])]
    g["pct_clinical_ci_lo"] = [round(100 * lo, 1) for lo, _ in ci]
    g["pct_clinical_ci_hi"] = [round(100 * hi, 1) for _, hi in ci]
    g.insert(0, "Code", code.reindex(g.index))
    g.insert(1, "Interpretation_Label", labels["Interpretation_Label"].reindex(g.index))
    g.insert(2, "Label", labels["Label"].reindex(g.index))
    g = g.reset_index().sort_values("n_reference_sentences", ascending=False)
    g.to_csv(f"{V}/robbert_reference_by_topic.csv", index=False)

    # 2. Missed messages: reference Clinical, model Non-Clinical (RobBERT)
    missed = set(pd.read_csv(f"{V}/robbert_message_false_negatives.csv")["message_id"])
    doc = pd.read_csv(f"{R}/robbert/robbert_final_document_info.csv", usecols=["message_id", "Topic"])
    topics_of = doc.drop_duplicates().groupby("message_id")["Topic"].apply(set)
    in_missed = doc[doc["message_id"].isin(missed)].drop_duplicates()
    by_topic = in_missed.groupby("Topic")["message_id"].nunique().rename("n_missed_messages")
    by_topic = by_topic.to_frame()
    by_topic["pct_of_missed"] = (100 * by_topic["n_missed_messages"] / len(missed)).round(1)
    by_topic.insert(0, "Code", code.reindex(by_topic.index))
    by_topic.insert(1, "Interpretation_Label", labels["Interpretation_Label"].reindex(by_topic.index))
    by_topic.reset_index().sort_values("n_missed_messages", ascending=False) \
        .to_csv(f"{V}/robbert_missed_messages_by_topic.csv", index=False)

    n1, n2 = (int(code.index[code == c][0]) for c in ("N1", "N2"))
    has = lambda t: {m for m in missed if t in topics_of[m]}
    ref = pd.read_csv(REFERENCE).set_index("message_id")["Final_Label"]
    details = {
        "missed_messages": {
            "n_reference_clinical": int((ref == "Clinical").sum()),
            "n_missed": len(missed),
            "pct_missed": round(100 * len(missed) / int((ref == "Clinical").sum()), 1),
            f"with_N1_topic_{n1}": len(has(n1)), f"with_N2_topic_{n2}": len(has(n2)),
            "with_N1_or_N2": len(has(n1) | has(n2)), "with_N1_and_N2": len(has(n1) & has(n2)),
        }
    }

    # 3. Reference messages whose prediction changes with the merged topics (Appendix E)
    a = message_prediction(f"{R}/robbert/robbert_final_document_info.csv",
                           f"{R}/robbert/robbert_final_topic_info_labeled.csv")
    b = message_prediction(f"{MERGED}/robbert_final_document_info.csv",
                           f"{MERGED}/robbert_final_topic_info_labeled.csv")
    a, b = a.reindex(ref.index), b.reindex(ref.index)
    ok = a.notna() & b.notna()
    changes = {}
    for lab in ("Clinical", "Non-Clinical"):
        s = ok & (ref == lab)
        to_c = s & ~a.astype(bool) & b.astype(bool)
        to_n = s & a.astype(bool) & ~b.astype(bool)
        changes[f"reference_{lab}"] = {
            "to_Clinical": int(to_c.sum()), "to_Non_Clinical": int(to_n.sum()),
            "to_Clinical_with_topic_8": int(sum(8 in topics_of[m] for m in ref.index[to_c])),
            "to_Non_Clinical_with_topic_87": int(sum(87 in topics_of[m] for m in ref.index[to_n])),
        }
    details["merged_vs_original_reference_messages"] = changes
    with open(f"{V}/validation_details.json", "w") as f:
        json.dump(details, f, indent=2)
    print(json.dumps(details, indent=2))
    print(f"N1 (topic {n1}) and N2 (topic {n2}) in the reference:")
    print(g[g["Topic"].isin([n1, n2])].to_string(index=False))


if __name__ == "__main__":
    main()
