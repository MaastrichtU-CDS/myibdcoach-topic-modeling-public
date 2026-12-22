"""Inter-annotator agreement on the transferred sentence-level reference set.

The two annotators labelled the sentences of the original preprocessing (7,180 sentences).
transfer_reference_annotations.py moved the adjudicated labels to the current sentences
(new_reference_set.csv; 7,029 sentences with a label). This script moves the two independent
annotations along the same links and reports agreement on exactly the reference set used for
validation. Where two old sentences now form one sentence and an annotator gave them different
labels, that annotator's label is Clinical (any-Clinical rule, as for messages).

Inputs (id and label columns only):
  data/annotations/sentence_annotations_agreement_no_text.xlsx
  data/annotations/new_reference_set.csv
  data/annotations/reference_messages_old_to_current.csv
Output: results/validation/agreement_sentence_level_reference_set.json
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from annotation_agreement import kappa_ci, norm  # noqa: E402

OLD = "data/annotations/sentence_annotations_agreement_no_text.xlsx"
NEW = "data/annotations/new_reference_set.csv"
MAP = "data/annotations/reference_messages_old_to_current.csv"
OUT = "results/validation/agreement_sentence_level_reference_set.json"
A1, A2 = "Annotations_TS", "Annotations_JZ"


def any_clinical(labels):
    labels = set(labels.dropna())
    return "Clinical" if "Clinical" in labels else ("Non-Clinical" if labels else None)


def main():
    old = pd.read_excel(OLD, usecols=["message_id", "sentence_id", A1, A2])
    old[A1], old[A2] = norm(old[A1]), norm(old[A2])
    msg_map = pd.read_csv(MAP).set_index("old_message_id")["current_message_id_alt"]
    old["current_message_id"] = old["message_id"].map(msg_map)

    ref = pd.read_csv(NEW)
    ref = ref[ref["Final_Annotations"].notna()]
    links = ref.assign(old_sentence_id=ref["old_sentence_ids"].str.split(";")).explode("old_sentence_id")
    links = links.merge(old[["current_message_id", "sentence_id", A1, A2]],
                        left_on=["message_id", "old_sentence_id"],
                        right_on=["current_message_id", "sentence_id"],
                        how="left", suffixes=("", "_old"))
    if links[[A1, A2]].isna().any().any():
        raise ValueError("Some reference sentences could not be linked to both annotations.")
    mixed = int(links.groupby(["message_id", "sentence_id"])[[A1, A2]].nunique().gt(1).any(axis=1).sum())
    g = links.groupby(["message_id", "sentence_id"]).agg(
        a1=(A1, any_clinical), a2=(A2, any_clinical), final=("Final_Annotations", "first")).reset_index()

    kappa, (lo, hi) = kappa_ci(g["a1"], g["a2"], g["message_id"])
    dis = g[g["a1"] != g["a2"]]
    table = pd.crosstab(g["a1"].rename(A1), g["a2"].rename(A2))
    report = {
        "reference_set": NEW, "annotators": [A1, A2],
        "n_sentences": len(g), "n_messages": int(g["message_id"].nunique()),
        "n_merged_with_mixed_labels_any_clinical": mixed,
        "percent_agreement": round(float((g["a1"] == g["a2"]).mean()), 4),
        "cohen_kappa": round(float(kappa), 4), "kappa_95ci_bootstrap": [round(lo, 4), round(hi, 4)],
        "bootstrap_unit": "message_id",
        "n_disagreements": len(dis),
        f"{A2}_clinical_{A1}_non_clinical": int((dis["a2"] == "Clinical").sum()),
        f"{A1}_clinical_{A2}_non_clinical": int((dis["a1"] == "Clinical").sum()),
        "disagreements_resolved_to": dis["final"].value_counts().to_dict(),
        "final_label_distribution": g["final"].value_counts().to_dict(),
        "agreement_table": {str(k): {str(kk): int(vv) for kk, vv in v.items()}
                            for k, v in table.to_dict().items()},
    }
    with open(OUT, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
