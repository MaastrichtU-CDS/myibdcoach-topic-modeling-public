#!/usr/bin/env python3
"""
Write the manual merge plan for hierarchical_merging.py from named topic groups.

Every group is merged into one topic (the target is the largest topic of the
group). The groups are also saved as JSON, as a record of the merge decisions.
Topic numbers refer to the original 151 RobBERT topics (the same numbers in the base model
and in the model after outlier reassignment).
"""
import json
from collections import Counter

import pandas as pd

import argparse
import os

DIR = "results/robbert_merged"         # merge of the model after outlier reassignment
PLAN_IN = "robbert_merge_plan.csv"          # from `inspect`
PLAN_OUT = "robbert_merge_plan_manual.csv"  # for `merge --plan`
GROUPS_OUT = "robbert_merge_groups.json"

GROUPS = {
    # --- Greetings and sign-offs ---
    "greetings_thanks": [66, 48, 20, 19, 141, 35, 118, 37, 122, 123, 98, 101, 75, 91, 82],
    "general_signoffs": [50, 32, 130, 138],          # far apart in the tree; manual decision (check 32)
    # --- Symptoms ---
    "cold_symptoms": [65, 85],
    "abdominal_complaints": [112, 80, 52, 111, 42],  # 42 sits in the "pain" branch; manual decision
    "perianal_complaints": [147, 113],
    "toilet_and_stool": [22, 100, 79, 77, 13, 55],
    "complaint_changes": [41, 15],                   # check 41 (intervals?)
    # --- Tests and results ---
    "stool_blood_test_procedure": [0, 1],
    "quantoncal_app": [102, 126],
    "calprotectin_results": [148, 14, 114, 34, 67],
    "test_result_inquiry": [54, 16],
    "periodic_check": [88, 36],
    "lab_forms": [58, 21],
    # --- Disease and medication ---
    "ibd_disease": [17, 115],                        # Crohn + colitis ulcerosa; 23 (vaccination) stays alone
    "biological_infusion": [120, 10, 106],
    "stelara_injection": [119, 140],
    "humira_simponi_injection": [124, 43, 6],        # 60 (vitamin injections) stays alone
    "corticosteroids": [12, 99],
    "general_medication": [26, 5],
    "enemas_rectal_foam": [70, 116],
    "suppositories": [146, 76, 46],                  # check 46 (Pentasa granulate is oral)
    "pharmacy_prescriptions": [78, 2, 30],
    # --- Procedures ---
    "endoscopic_examination": [49, 24, 72],          # check 24 and 72
    "endoscopy_preparation": [51, 135],
    "endoscopy_scheduling": [69, 127],
    "surgery": [125, 28],
    # --- Care contacts ---
    "doctor_contact": [96, 4],                       # MDL arts + huisarts
    "outpatient_appointments": [57, 7, 18],
    "planning_timing": [93, 44],                     # not MRI-specific; 47 (MRI/CT) stays alone
    "telephone_contact": [73, 27, 38, 132, 87],
    # --- Daily life and conversation ---
    "work_disease_management": [142, 62],
    "eating_drinking": [143, 33],
    "how_it_is_going": [74, 68],
    "mistakes": [134, 150],
    "advice_and_options": [45, 31, 9, 25, 61],       # check: 45/31 are waiting/being informed
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=DIR)
    ap.add_argument("--groups-json", default=None,
                    help="JSON with a 'groups' entry (name -> topics) instead of GROUPS below.")
    a = ap.parse_args()
    d = a.dir
    if a.groups_json is None and os.path.exists(os.path.join(d, "merge_config.json")):
        a.groups_json = os.path.join(d, "merge_config.json")   # the groups of the reported merge
    groups = json.load(open(a.groups_json))["groups"] if a.groups_json else GROUPS
    plan_in, plan_out, groups_out = (os.path.join(d, f) for f in (PLAN_IN, PLAN_OUT, GROUPS_OUT))
    plan = pd.read_csv(plan_in)
    sizes = plan.set_index("topic")["size_unique"]

    # Sanity checks: every topic exists and is in at most one group
    all_topics = [t for topics in groups.values() for t in topics]
    unknown = sorted(set(all_topics) - set(sizes.index))
    if unknown:
        raise ValueError(f"Topics not in the plan: {unknown}")
    repeated = [t for t, n in Counter(all_topics).items() if n > 1]
    if repeated:
        raise ValueError(f"Topics in more than one group: {repeated}")

    plan["merge_into"] = pd.NA   # only the manual decisions below
    for name, topics in groups.items():
        target = sizes.loc[topics].idxmax()   # merge into the largest topic of the group
        plan.loc[plan["topic"].isin(topics) & (plan["topic"] != target), "merge_into"] = target
        print(f"{name:<26} {len(topics):>2} topics -> {target:>3}  "
              f"({int(sizes.loc[topics].sum()):,} unique sentences)")

    plan.to_csv(plan_out, index=False)
    with open(groups_out, "w") as f:
        json.dump(groups, f, indent=2)
    n_merged = len(all_topics) - len(groups)
    print(f"\n{len(all_topics)} topics in {len(groups)} groups: {len(sizes)} -> "
          f"{len(sizes) - n_merged} topics. Saved {plan_out}")


if __name__ == "__main__":
    main()
