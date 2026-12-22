#!/usr/bin/env python3
"""
Labels of the merged topics, derived from the labeled base topics and the merge config.

  Interpretation_Label  group_labels[group] from the merge config; a topic that was not merged
                        keeps its own description
  Label                 the label all member topics share; for groups whose members disagree,
                        merged_labels[group]["Label"] from the config (an error if missing)
  Greeting_or_Signature      "yes" if all member topics are flagged, unless merged_labels overrides it

Sizes come from the merged model's topic info (robbert_final_topic_info.csv in --dir), which
must be the merge of the model after outlier reassignment (merge_without_text.py --reduced, or
hierarchical_merging.py merge --model-version reduced).

  python scripts/topic_modeling/label_merged_topics.py --dir results/robbert_merged
"""
import argparse
import json
import os

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="results/robbert_merged")
    p.add_argument("--config", default=None, help="Default: <dir>/merge_config.json")
    p.add_argument("--base-labels", default="results/robbert/robbert_final_topic_info_labeled.csv")
    p.add_argument("--model-name", default="robbert")
    a = p.parse_args()
    cfg = json.load(open(a.config or os.path.join(a.dir, "merge_config.json")))
    base = pd.read_csv(a.base_labels).set_index("Topic")
    mapping = pd.read_csv(os.path.join(a.dir, f"{a.model_name}_topic_mapping.csv"))
    mapping = mapping[mapping["base_topic"] != -1]
    info = pd.read_csv(os.path.join(a.dir, f"{a.model_name}_final_topic_info.csv"))

    group_of = {t: g for g, members in cfg["groups"].items() for t in members}
    overrides = {k: v for k, v in cfg.get("merged_labels", {}).items() if not k.startswith("_")}
    flagged = base["Greeting_or_Signature"].fillna("no").astype(str).str.lower().eq("yes")
    rows = []
    for merged, g in mapping.groupby("merged_topic"):
        members = sorted(g["base_topic"], key=lambda t: -base.loc[t, "Count"])
        groups = {group_of.get(t) for t in members}
        if len(members) > 1 and (len(groups) != 1 or None in groups):
            raise ValueError(f"Merged topic {merged} ({members}) does not match one config group.")
        group = groups.pop() if len(members) > 1 else None
        labels = base.loc[members, "Label"].unique()
        ov = overrides.get(group, {})
        if len(labels) == 1:
            label, source = labels[0], "members agree" if group else "single topic"
        elif "Label" in ov:
            label, source = ov["Label"], "merge config (mixed members)"
        else:
            raise ValueError(f"Group {group} has mixed member labels; add merged_labels.{group}.Label "
                             "to the merge config.")
        if "Label" in ov and len(labels) == 1 and ov["Label"] != label:
            label, source = ov["Label"], "merge config"
        greeting_sig = "yes" if flagged.loc[members].all() else "no"
        greeting_sig = ov.get("Greeting_or_Signature", greeting_sig)
        rows.append({
            "Topic": merged,
            "Group": group or "",
            "Interpretation_Label": (cfg["group_labels"][group] if group
                                     else base.loc[members[0], "Interpretation_Label"]),
            "Label": label,
            "Label_mixed_members": len(labels) > 1,
            "Greeting_or_Signature": greeting_sig,
            "Member_topics": " ".join(map(str, members)),
            "Member_labels": " | ".join(f"{t}:{base.loc[t, 'Label']}" for t in members),
            "Member_interpretations": " | ".join(base.loc[members, "Interpretation_Label"].astype(str)),
            "Label_source": source,
            "Label_note": ov.get("reason", ""),
        })
    labels = pd.DataFrame(rows)
    out = info.merge(labels, on="Topic", how="left", validate="one_to_one")
    if out["Label"].isna().any():
        raise ValueError("Topics without a label: " + str(out.loc[out["Label"].isna(), "Topic"].tolist()))
    path = os.path.join(a.dir, f"{a.model_name}_final_topic_info_labeled.csv")
    out.to_csv(path, index=False)
    n = out["Label"].value_counts()
    print(f"{len(out)} merged topics ({int((out['Group'] != '').sum())} merged groups, "
          f"{int((out['Group'] == '').sum())} unchanged): {n.get('Clinical', 0)} Clinical, "
          f"{n.get('Non-Clinical', 0)} Non-Clinical, {int(out['Greeting_or_Signature'].eq('yes').sum())} "
          f"greeting/signature; {int(out['Label_mixed_members'].sum())} with mixed member labels -> {path}")


if __name__ == "__main__":
    main()
