#!/usr/bin/env python3
"""
Apply the resolved message-level disagreements to the message reference files.

Two clinicians (DE, YFC) independently annotated a first sample of 200 messages; their 24
disagreements were discussed by the two clinicians and resolved ("Final decision" in
data/annotations/annotation_disagreement_resolved_no_text.xlsx, current message ids).
This script sets the final label of those messages in:

  message_double_annotation_yfc_de.csv  Final_Label = the shared label of DE and YFC, or the
                                        resolved label where they disagree (all 200 messages)
  message_reference_current_ids.csv     Final_Label of the 24 messages = the resolved label
                                        (the reference set of 2,321 messages used in Table 2)
  message_reference_yfc_subset.csv      Final_Label of the 24 messages = the resolved label
                                        (the 195 double-annotated messages that map to current
                                        messages)

The files are rewritten in place; running the script again changes nothing.

Usage (from the repository root):
  python scripts/topic_modeling/apply_message_resolution.py [--annotations data/annotations]
"""
import argparse
import os

import pandas as pd

LABELS = {"clinical": "Clinical", "non-clinical": "Non-Clinical"}


def norm(s):
    out = s.astype(str).str.strip().str.lower().map(LABELS)
    if out.isna().any():
        raise ValueError(f"Unknown labels: {sorted(s[out.isna()].astype(str).unique())}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--annotations", default="data/annotations")
    p.add_argument("--resolved", default="annotation_disagreement_resolved_no_text.xlsx")
    a = p.parse_args()
    path = lambda f: os.path.join(a.annotations, f)

    res = pd.read_excel(path(a.resolved))
    res = pd.DataFrame({"message_id": res["message_id"], "DE": norm(res["annotation_donna"]),
                        "YFC": norm(res["annotation_yufan"]), "resolved": norm(res["Final decision"])})
    if res["message_id"].duplicated().any() or (res["DE"] == res["YFC"]).any():
        raise ValueError("The resolved file should list each disagreement once.")
    resolved = res.set_index("message_id")["resolved"]

    # 200 double-annotated messages
    f = path("message_double_annotation_yfc_de.csv")
    dbl = pd.read_csv(f)
    check = dbl.merge(res, on="message_id", how="inner", suffixes=("", "_resolved_file"))
    if len(check) != len(res) or (check["DE_original"] != check["DE"]).any() \
            or (check["YFC"] != check["YFC_resolved_file"]).any():
        raise ValueError("The annotations in the resolved file do not match the double-annotation file.")
    disagree = dbl["DE_original"] != dbl["YFC"]
    if set(dbl.loc[disagree, "message_id"]) != set(res["message_id"]):
        raise ValueError("The resolved file does not cover exactly the disagreements.")
    new = dbl["DE_original"].where(~disagree, dbl["message_id"].map(resolved))
    print(f"{f}: {int((new != dbl['Final_Label']).sum())} final labels changed")
    dbl["Final_Label"] = new
    dbl.to_csv(f, index=False)

    # reference sets
    for name in ("message_reference_current_ids.csv", "message_reference_yfc_subset.csv"):
        f = path(name)
        ref = pd.read_csv(f)
        hit = ref["message_id"].isin(resolved.index)
        if hit.sum() != len(resolved):
            raise ValueError(f"{name}: {hit.sum()} of the {len(resolved)} resolved messages found.")
        new = ref["Final_Label"].where(~hit, ref["message_id"].map(resolved))
        print(f"{f}: {int((new != ref['Final_Label']).sum())} labels changed; "
              f"{new.value_counts().to_dict()}")
        ref["Final_Label"] = new
        ref.to_csv(f, index=False)


if __name__ == "__main__":
    main()
