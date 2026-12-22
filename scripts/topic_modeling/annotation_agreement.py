#!/usr/bin/env python3
"""
Inter-annotator agreement and the adjudicated reference standard.

Works for the sentence-level reference set (annotators TS and JZ, disagreements
resolved by RF) and for the message-level set (two clinicians, disagreements
resolved by discussion).

Reports: n, percent agreement, Cohen's kappa with a 95% bootstrap CI, the 2x2
agreement table, and how many disagreements were resolved in each direction.
Writes the final (adjudicated) labels.

Sentence level (as in the revision):
  python scripts/topic_modeling/annotation_agreement.py \
      --input data/annotations/sentence_annotations_agreement.xlsx \
      --annotator Annotations_TS --annotator Annotations_JZ \
      --adjudication "Final decision" --adjudication Annotations_RF \
      --keep message_id sentence_id sentence \
      --output data/annotations/sentence_annotations_final.csv \
      --report results/validation/agreement_sentence_level.json

Message level:
  python scripts/topic_modeling/annotation_agreement.py \
      --input data/annotations/message_annotations.xlsx \
      --annotator Annotation_clinician1 --annotator Annotation_clinician2 \
      --adjudication Consensus --keep message_id \
      --output data/annotations/message_annotations_final.csv \
      --final-column Final_Label \
      --report results/validation/agreement_message_level.json
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

NORMALISE = {"c": "Clinical", "clinical": "Clinical", "n": "Non-Clinical",
             "non-clinical": "Non-Clinical", "nonclinical": "Non-Clinical",
             "a": "Non-Clinical", "administrative": "Non-Clinical", "m": "Clinical"}


def norm(series):
    s = series.astype("string").str.strip().str.lower()
    out = s.map(NORMALISE)
    unknown = s[out.isna() & s.notna()].unique()
    if len(unknown):
        raise ValueError(f"Unknown label values: {list(unknown)[:10]}")
    return out


def percent_agreement(a, b):
    return float(np.mean(np.asarray(a) == np.asarray(b)))


def kappa_ci(a, b, groups=None, n_boot=2000, seed=42):
    """Cohen's kappa with a percentile bootstrap CI. If groups (e.g. message ids) are given,
    whole groups are resampled, because sentences from the same message are not independent."""
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    if groups is None:
        groups = np.arange(len(a))
    groups = np.asarray(groups)
    ids, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(ids))]
    boots = []
    for _ in range(n_boot):
        i = np.concatenate([members[k] for k in rng.integers(0, len(ids), len(ids))])
        if len(set(a[i])) > 1 or len(set(b[i])) > 1:
            boots.append(cohen_kappa_score(a[i], b[i]))
    return cohen_kappa_score(a, b), tuple(np.percentile(boots, [2.5, 97.5]))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--annotator", action="append", required=True,
                   help="Column of an independent annotator (give exactly two).")
    p.add_argument("--adjudication", action="append", default=[],
                   help="Column(s) with the adjudicated label, used in order for disagreements.")
    p.add_argument("--keep", nargs="+", default=["message_id", "sentence_id", "sentence"])
    p.add_argument("--final-column", default="Final_Annotations")
    p.add_argument("--cluster", default="message_id",
                   help="Column whose groups are resampled in the kappa bootstrap (default message_id).")
    p.add_argument("--output", required=True)
    p.add_argument("--report", default=None)
    args = p.parse_args()
    if len(args.annotator) != 2:
        raise ValueError("Give exactly two --annotator columns.")

    read = pd.read_excel if args.input.endswith((".xlsx", ".xls")) else pd.read_csv
    data = read(args.input)
    a1, a2 = (norm(data[c]) for c in args.annotator)
    both = a1.notna() & a2.notna()
    if (~both).any():
        print(f"Warning: {(~both).sum()} rows without two annotations are left out of the agreement.")
    groups = data.loc[both, args.cluster] if args.cluster in data.columns else None
    kappa, (lo, hi) = kappa_ci(a1[both], a2[both], groups)
    table = pd.crosstab(a1[both].rename(args.annotator[0]), a2[both].rename(args.annotator[1]))

    # Final label: agreed label, otherwise the first available adjudication column
    final = a1.where(a1 == a2)
    for col in args.adjudication:
        final = final.fillna(norm(data[col]).where(final.isna()))
    disagree = both & (a1 != a2)
    unresolved = int(final.isna().sum())
    data[args.final_column] = final

    report = {
        "input": args.input, "annotators": args.annotator, "n_double_annotated": int(both.sum()),
        "percent_agreement": round(percent_agreement(a1[both], a2[both]), 4),
        "cohen_kappa": round(float(kappa), 4), "kappa_95ci_bootstrap": [round(lo, 4), round(hi, 4)],
        "bootstrap_unit": args.cluster if groups is not None else "row",
        "n_disagreements": int(disagree.sum()),
        "disagreements_resolved_to": final[disagree].value_counts().to_dict(),
        "n_unresolved": unresolved,
        "final_label_distribution": final.value_counts().to_dict(),
        "agreement_table": {str(k): {str(kk): int(vv) for kk, vv in v.items()}
                            for k, v in table.to_dict().items()},
    }
    print(json.dumps(report, indent=2))
    if unresolved:
        print(f"Warning: {unresolved} rows have no final label.")

    keep = [c for c in args.keep if c in data.columns] + [args.final_column]
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    data[keep].to_csv(args.output, index=False)
    print(f"Final labels saved to {args.output}")
    if args.report:
        os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
        with open(args.report, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
