#!/usr/bin/env python3
"""
Build the Supplementary Tables S1-S6 workbook from the result files.

  S1           grid search (results/model_comparison/model_comparison_revision.csv)
  S2a/S2b      seed stability: 10 UMAP seeds on the processor type and threads of the primary
               fit (Intel Xeon Platinum 8360Y, results/seed_stability/intel/<model>/): topics
               and agreement with the primary model per seed (S2a) and between all pairs of
               seeds (S2b); S2a also has seed 42 on AMD EPYC 7F72 with the same 4 threads
               as hardware check (results/seed_stability/amd_seed42/<model>/; identical
               to seed 42 of the first AMD run in results/seed_stability/amd_10_seeds/, not reported)
  S3a/S3b/S3c  topics of RobBERT (151, the main analysis) / merged RobBERT (80) / Qwen3 with
               labels and top words (results/<model>/*_final_topic_info_labeled.csv; merged:
               results/robbert_merged/, the merge of the model after outlier
               reassignment); Code = the codes C1.., N1.. of the topic ranking
               (results/<model>/message_analysis/topic_ranking.csv), rows in that order, the
               greeting and signature topics last
  S4a/S4b      workflow scenarios: share of exclusively Non-Clinical messages and validation
               (results/*/message_analysis/workflow_sensitivity.csv,
                results/validation/validation_metrics_scenarios.csv)
  S5           topic co-occurrence in messages, the 151 RobBERT topics
               (results/robbert/message_analysis/topic_cooccurrence_pairs.csv)
  S6           the 80 merged topics and their member topics (from the merged labeled topic
               file and results/robbert_merged/merge_config.json)

Merged topic words: merging re-fits the c-TF-IDF words, which needs the sentence text
(hierarchical_merging.py merge --model-version reduced, run in the secure environment). If only
merge_without_text.py has been run on a new plan, the words of new merged groups are the member
topics' words interleaved by size (column Top_words_source).

With --compare, every sheet is compared cell by cell with an existing workbook (e.g. the
submitted one), so you can check that a rerun reproduces the published tables.

Usage:
  python scripts/topic_modeling/build_supplementary_tables.py \
      [--output results/Supplementary_Tables_S1-S6.xlsx] [--compare <submitted workbook>]
"""
import argparse
import glob
from ast import literal_eval

import numpy as np
import pandas as pd

R = "results"


def top_words(rep, n=10):
    words = literal_eval(rep) if isinstance(rep, str) else list(rep)
    return ", ".join(str(w) for w in words[:n])


G_CODE = "not included in visualization/co-occurrence counts"


def topic_codes(path):
    """Codes C1.., N1.. of the topic ranking (message_analysis.py, next to the labeled topic
    file) and the sort key that keeps the ranking order; greeting and signature topics (G) get
    G_CODE instead of a code and come last, by size."""
    import os
    rank = pd.read_csv(os.path.join(os.path.dirname(path), "message_analysis", "topic_ranking.csv"))
    group = rank["Code"].str[0].map({"C": 0, "N": 1, "G": 2})
    rank = rank.assign(_order=group * 10000 + rank["Code"].str[1:].astype(int),
                       Code=rank["Code"].where(group < 2, G_CODE))
    return rank.set_index("Topic")[["Code", "_order"]]


def topics_sheet(path, merged=False):
    d = pd.read_csv(path)
    d = d[d["Topic"] != -1].join(topic_codes(path), on="Topic", validate="one_to_one")
    if d["Code"].isna().any():
        raise ValueError(f"Topics without a code in the ranking: {d.loc[d['Code'].isna(), 'Topic'].tolist()}")
    d = d.sort_values("_order")
    out = pd.DataFrame({"Code": d["Code"], "Topic": d["Topic"],
                        "Interpretation_Label": d["Interpretation_Label"], "Label": d["Label"]})
    if "Greeting_or_Signature" in d.columns:  # left out of the labeled topics in the data maps
        out["Greeting_or_Signature"] = d["Greeting_or_Signature"].fillna("no")
    if merged:
        out["Member_topics"] = d["Member_topics"]
    out["Sentences"] = d["Count"]
    out["Sentences_%"] = d["Frequency (%)"]
    out["Messages"] = d["Messages"]
    out["Top_words_NL"] = d["Representation"].map(top_words)
    if merged and "Words_source" in d.columns:
        out["Top_words_source"] = d["Words_source"].replace(
            {"interleaved from member topics": "member topics' words, interleaved (re-fit pending)",
             "base model": "unchanged topic"})
    return out.reset_index(drop=True)


MERGED = f"{R}/robbert_merged"   # merge of the model after outlier reassignment


def merged_overview_sheet():
    """S6: one row per merged topic with its member topics and their (exact) top words."""
    import json
    cfg = json.load(open(f"{MERGED}/merge_config.json"))
    theme = {g: t for t, gs in cfg["themes"].items() for g in gs}
    single_theme = {int(k): v for k, v in cfg.get("single_themes", {}).items()}
    lab = pd.read_csv(f"{MERGED}/robbert_final_topic_info_labeled.csv").sort_values("Count", ascending=False)
    base = pd.read_csv(f"{R}/robbert/robbert_final_topic_info_labeled.csv").set_index("Topic")
    rows = []
    for _, r in lab.iterrows():
        members = [int(t) for t in str(r["Member_topics"]).split()]
        group = r["Group"] if isinstance(r["Group"], str) and r["Group"] else None
        rows.append({
            "Merged_topic": r["Topic"],
            "Theme": theme.get(group, "No theme") if group else single_theme.get(members[0], "No theme"),
            "Topic_description": r["Interpretation_Label"],
            "Label": r["Label"],
            "Greeting_or_Signature": r["Greeting_or_Signature"],
            "Type": "Merged group" if group else "Single topic",
            "N_base_topics": len(members),
            "Base_topics": ", ".join(map(str, members)),
            "Sentences": r["Count"],
            "Sentences_pct": r["Frequency (%)"],
            "Messages": r["Messages"],
            "Base_topic_descriptions": " | ".join(f"{t}: {base.loc[t, 'Interpretation_Label']}" for t in members),
            "Base_topic_labels": " | ".join(f"{t}: {base.loc[t, 'Label']}" for t in members),
            "Base_topic_words": " | ".join(f"{t}: {top_words(base.loc[t, 'Representation'], 4)}"
                                           for t in members),
            "Label_note": r.get("Label_note", "") if isinstance(r.get("Label_note", ""), str) else "",
        })
    return pd.DataFrame(rows)


SEED_DIR = "seed_stability/intel"   # 10 seeds on the processor type and threads of the primary fit
HARDWARE_DIR = "seed_stability/amd_seed42"   # seed 42 on AMD EPYC 7F72, 4 threads


def seed_csv(folder, m, pattern):
    f = glob.glob(f"{R}/{folder}/{m}/{pattern}")
    if len(f) != 1:
        raise FileNotFoundError(f"{R}/{folder}/{m}/{pattern}")
    return pd.read_csv(f[0])


def seed_topics_sheet():
    """S2a: the 10 seeds on Intel (seed stability) and seed 42 on AMD (hardware check)."""
    parts = []
    for m in ("robbert", "qwen3"):
        parts.append(seed_csv(SEED_DIR, m, "*_metrics_per_seed.csv")
                     .assign(model=m, analysis="Seed stability", threads=4))
        amd = seed_csv(HARDWARE_DIR, m, "*_metrics_per_seed.csv")
        parts.append(amd[amd["seed"] == 42].assign(model=m, analysis="Hardware check (seed 42)",
                                                   threads=4))
    out = pd.concat(parts, ignore_index=True)
    lead = ["model", "analysis", "seed", "processor", "threads", "host"]
    return out[lead + [c for c in out.columns if c not in lead]]


def seed_pairs_sheet():
    """S2b: agreement between every pair of the 10 seeds on Intel."""
    return pd.concat([seed_csv(SEED_DIR, m, "*_pairwise_stability.csv").assign(model=m)
                      for m in ("robbert", "qwen3")], ignore_index=True)


def build():
    sheets = {
        "S1 Grid search": pd.read_csv(f"{R}/model_comparison/model_comparison_revision.csv")
        .drop(columns=["run_id", "source_file"], errors="ignore"),
        "S2a Seeds topics": seed_topics_sheet(),
        "S2b Seeds pairwise": seed_pairs_sheet(),
        "S3a RobBERT topics": topics_sheet(f"{R}/robbert/robbert_final_topic_info_labeled.csv"),
        "S3b Merged topics": topics_sheet(f"{MERGED}/robbert_final_topic_info_labeled.csv", merged=True),
        "S3c Qwen3 topics": topics_sheet(f"{R}/qwen3/qwen3_final_topic_info_labeled.csv"),
    }
    wf = [pd.read_csv(f"{R}/{d}/message_analysis/workflow_sensitivity.csv").assign(model=m)
          for m, d in (("robbert", "robbert"), ("robbert_merged", "robbert_merged"))]
    wf = pd.concat(wf, ignore_index=True)
    sheets["S4a Workflow scenarios"] = wf[["model"] + [c for c in wf.columns if c != "model"]]
    sv = pd.read_csv(f"{R}/validation/validation_metrics_scenarios.csv")
    sheets["S4b Scenario validation"] = sv[sv["model"].isin(["robbert", "robbert_merged", "qwen3"])] \
        .reset_index(drop=True)
    sheets["S5 Co-occurrence"] = pd.read_csv(
        f"{R}/robbert/message_analysis/topic_cooccurrence_pairs.csv")
    sheets["S6 Merged topics"] = merged_overview_sheet()
    return sheets


def same(a, b):
    if pd.isna(a) and pd.isna(b):
        return True
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
        return bool(np.isclose(float(a), float(b), rtol=1e-6, atol=1e-9))
    return str(a).strip() == str(b).strip()


def compare(sheets, path):
    ref = pd.read_excel(path, sheet_name=None)
    ok = True
    for name, new in sheets.items():
        if name not in ref:
            print(f"{name}: not in {path}")
            ok = False
            continue
        old = ref[name]
        if "Topic" in new.columns and len(old) == len(new):  # rows with equal counts may swap
            old = old.sort_values("Topic", kind="stable").reset_index(drop=True)
            new = new.sort_values("Topic", kind="stable").reset_index(drop=True)
        if list(old.columns) != list(new.columns) or old.shape != new.shape:
            print(f"{name}: shape/columns differ: {old.shape} vs {new.shape}")
            ok = False
            continue
        diff = [(i, c) for c in new.columns for i in range(len(new)) if not same(new.at[i, c], old.at[i, c])]
        print(f"{name}: {'identical' if not diff else f'{len(diff)} cells differ, e.g. {diff[:3]}'}")
        ok &= not diff
    print("All sheets identical." if ok else "Differences found (see above).")
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--output", default=f"{R}/Supplementary_Tables_S1-S6.xlsx")
    p.add_argument("--compare", default=None, help="Existing workbook to compare with.")
    args = p.parse_args()
    sheets = build()
    with pd.ExcelWriter(args.output) as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
    print(f"Saved {args.output}")
    if args.compare:
        compare(sheets, args.compare)


if __name__ == "__main__":
    main()
