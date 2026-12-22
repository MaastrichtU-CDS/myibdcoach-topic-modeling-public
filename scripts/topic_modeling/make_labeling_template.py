#!/usr/bin/env python3
"""
Topic labeling for the revised models.

Every topic gets
  Interpretation_Label : short English description of the topic
  Label                : Clinical / Non-Clinical (definitions in Section 2.3)
  Macro_Category       : one of MACRO_CATEGORIES (actionable macro-topics)
  Greeting_or_Signature        : yes/no - greetings, thanks, sign-offs, sender details (left out of the data
                         map and the topic co-occurrence analysis)
  Rationale            : free text, e.g. why a borderline topic is (Non-)Clinical

Step 1 - create the sheets:
    python scripts/topic_modeling/make_labeling_template.py create
  results/labeling/robbert_topics_for_labeling.csv    per model, WITH suggestions
  results/labeling/qwen3_topics_for_labeling.csv      (see below)
  results/labeling/blinded_topics_for_labeling.csv    RobBERT + Qwen3 topics shuffled,
                                                      neutral codes, NO model identity
                                                      and NO suggestions -> give this
                                                      to the labelers (JZ, AA, MP)
  results/labeling/blinded_key.csv                    code -> model/topic (keep away
                                                      from the labelers)

  Suggestions: each new topic is matched to the topic of the previous submission
  (157 RobBERT topics, labeled by JZ and reviewed by AA and MP) with the most
  similar top-10 words (Jaccard overlap); its Label and Interpretation_Label are
  copied as a suggestion, with the overlap as a confidence indication. They are
  a starting point for the per-model sheets, not labels.

Step 2 - after labeling, collect the labels:
    python scripts/topic_modeling/make_labeling_template.py collect \
        --labeled results/labeling/blinded_topics_for_labeling_FILLED.csv
  -> results/robbert/robbert_final_topic_info_labeled.csv
     results/qwen3/qwen3_final_topic_info_labeled.csv
     results/robbert_merged/robbert_final_topic_info_labeled.csv
       (merged topics: label derived from their member topics; merged topics whose
        members have different labels are labeled Clinical (conservative) and
        listed in results/labeling/merged_topics_with_mixed_labels.csv for review)

Step 2b - provisional labels from the suggestions (pipeline testing ONLY):
    python scripts/topic_modeling/make_labeling_template.py provisional
  -> the same files under results/provisional/ (never report these numbers)
"""
import argparse
import os
import re
from ast import literal_eval

import numpy as np
import pandas as pd

OUT_DIR = "results/labeling"
PREVIOUS_LABELS = "results/labeling/previous_submission_topic_labels.csv"
MODELS = {
    "robbert": "results/robbert",
    "qwen3": "results/qwen3",
}
MERGED_DIR = "results/robbert_merged"
LABEL_COLUMNS = ["Interpretation_Label", "Label", "Macro_Category", "Greeting_or_Signature", "Rationale"]

MACRO_CATEGORIES = [
    "Medication & prescriptions",
    "Symptoms & disease activity",
    "Tests, samples & results",
    "Procedures, treatment & referrals",
    "Appointments & scheduling",
    "Contact & communication",
    "Administrative & technical",
    "Daily life & general health",
    "Advice & general questions",
    "Social remarks",
]

# Keyword rules to SUGGEST a macro category from a (suggested) interpretation label.
# Checked in order; the first match wins. Keywords match at the start of a word
# (so "ointment" does not match "appointment").
MACRO_RULES = [
    ("Social remarks", ["greet", "thank", "appreciation", "well wish", "sign-off", "closing"]),
    ("Medication & prescriptions", ["painkiller"]),
    ("Tests, samples & results", ["sample", "submitting", "result", "inquiry", "calprotectin", "test",
                                  "lab", "marker", "drug level", "blood draw", "blood test",
                                  "blood drug"]),
    ("Symptoms & disease activity", ["blood in stool", "blood loss", "pain", "stool", "bowel movement",
                                     "bowel symptom", "diarr", "toilet", "symptom", "flare", "fatigue",
                                     "fever", "infection", "skin", "nausea", "nasua", "headache", "joint",
                                     "anal", "cramp", "discomfort", "unwell", "inflammation", "weight",
                                     "sleep", "throat", "urine", "heart", "coronavirus", "mucus"]),
    ("Medication & prescriptions", ["medication", "prescription", "tablet", "injection", "infusion",
                                    "humira", "entyvio", "remicade", "infliximab", "vedolizumab",
                                    "ustekinumab", "budesonide", "beclometasone", "azathoprine",
                                    "azathioprine", "purinethol", "thioguanine", "prednison",
                                    "mesalazine", "cortiment", "enema", "suppositor", "ointment",
                                    "painkiller", "antibiotic", "vitamin", "iron", "stomach acid",
                                    "vaccination", "pharmacy", "biological"]),
    ("Procedures, treatment & referrals", ["colonoscopy", "colononscopy", "endoscopy", "surgery",
                                           "stoma", "mri", "imaging", "bowel preparation", "referral",
                                           "consultation", "admission", "investigation",
                                           "dermatology", "reumatology", "rheumatology",
                                           "ophthalmology"]),
    ("Appointments & scheduling", ["appointment", "scheduling", "date & time", "waiting time",
                                   "follow-up"]),
    ("Contact & communication", ["phone", "telephone", "e-mail", "email", "post", "contact", "reply",
                                 "response", "discussion", "error", "miscommunication",
                                 "correspondence"]),
    ("Administrative & technical", ["app", "questionnaire", "insurance", "pick-up", "supply", "form"]),
    ("Daily life & general health", ["work", "travel", "pregnan", "stress", "worr", "diet", "drink",
                                     "nutrition", "update", "study", "crohn", "ibd"]),
    ("Advice & general questions", ["advice", "option", "possibilit", "question", "next step"]),
]


# ============================================================
# Helpers
# ============================================================
def parse_words(value):
    if isinstance(value, str):
        value = value.strip()
        try:
            return [str(w).strip() for w in literal_eval(value)]
        except (ValueError, SyntaxError):
            return [w.strip() for w in value.strip("[]").split(",") if w.strip()]
    return list(value) if isinstance(value, (list, tuple)) else []


def suggest_macro(interpretation):
    text = str(interpretation).lower()
    for category, keywords in MACRO_RULES:
        if any(re.search(r"\b" + re.escape(k), text) for k in keywords):
            return category
    return ""


def load_previous():
    prev = pd.read_csv(PREVIOUS_LABELS)
    prev["words"] = prev["Representation"].map(parse_words)
    # Word-level Dutch -> English dictionary from the previous translations (only
    # where the translated list is aligned with the Dutch list)
    dictionary = {}
    for nl, en in zip(prev["words"], prev["Translation"].map(parse_words)):
        if len(nl) == len(en):
            for w_nl, w_en in zip(nl, en):
                dictionary.setdefault(w_nl, w_en)
    return prev, dictionary


def topic_table(model_name, directory):
    """Topic info with counts including duplicate sentences when available."""
    final = os.path.join(directory, f"{model_name}_final_topic_info.csv")
    if os.path.exists(final):
        info = pd.read_csv(final)
    else:  # e.g. qwen3 before postprocess_topics.py: counts of unique sentences only
        info = pd.read_csv(os.path.join(directory, f"{model_name}_topic_info_reduced.csv"))
        info = info.rename(columns={"Count": "Count_unique"})
        print(f"{final} not found: using unique-sentence counts for {model_name} "
              f"(run postprocess_topics.py --model-name {model_name} --results-dir {directory}).")
    info = info.drop(columns=["Representative_Docs"], errors="ignore")
    return info[info["Topic"] != -1].reset_index(drop=True)


def add_suggestions(info, prev, dictionary):
    words = info["Representation"].map(parse_words)
    prev_sets = [set(w) for w in prev["words"]]
    rows = []
    for ws in words:
        sims = [len(set(ws) & p) / len(set(ws) | p) if ws else 0.0 for p in prev_sets]
        best = int(np.argmax(sims))
        rows.append({
            "Top_words_EN_draft": ", ".join(dictionary.get(w, f"<{w}>") for w in ws),
            "Suggested_Interpretation": prev.at[best, "Interpretation_Label"],
            "Suggested_Label": str(prev.at[best, "Label"]).strip(),
            "Suggested_Macro_Category": suggest_macro(prev.at[best, "Interpretation_Label"]),
            "Suggestion_overlap": round(sims[best], 3),
            "Suggestion_confidence": ("high" if sims[best] >= 0.5 else
                                      "medium" if sims[best] >= 0.25 else "low - label manually"),
            "Matched_previous_topic": int(prev.at[best, "Topic"]),
            "Matched_previous_words": ", ".join(prev.at[best, "words"]),
        })
    return pd.concat([info.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def count_column(info):
    return "Count" if "Count" in info.columns else "Count_unique"


# ============================================================
# create
# ============================================================
def create(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    prev, dictionary = load_previous()
    blinded = []
    for model_name, directory in MODELS.items():
        info = add_suggestions(topic_table(model_name, directory), prev, dictionary)
        for col in LABEL_COLUMNS:
            info[col] = ""
        path = os.path.join(OUT_DIR, f"{model_name}_topics_for_labeling.csv")
        info.to_csv(path, index=False)
        print(f"{model_name}: {len(info)} topics -> {path} | suggestion confidence: "
              f"{info['Suggestion_confidence'].value_counts().to_dict()}")
        n = count_column(info)
        blinded.append(pd.DataFrame({
            "model": model_name, "Topic": info["Topic"],
            "Top_words_NL": info["Representation"].map(lambda v: ", ".join(parse_words(v))),
            "Top_words_EN_draft": info["Top_words_EN_draft"],
            "Share_of_sentences_pct": (info[n] / info[n].sum() * 100).round(2),
        }))

    blinded = pd.concat(blinded, ignore_index=True).sample(frac=1, random_state=args.seed)
    blinded.insert(0, "Code", [f"T{i:03d}" for i in range(1, len(blinded) + 1)])
    blinded[["Code", "model", "Topic"]].to_csv(os.path.join(OUT_DIR, "blinded_key.csv"), index=False)
    sheet = blinded.drop(columns=["model", "Topic"])
    for col in LABEL_COLUMNS:
        sheet[col] = ""
    sheet.to_csv(os.path.join(OUT_DIR, "blinded_topics_for_labeling.csv"), index=False)
    with open(os.path.join(OUT_DIR, "macro_categories.txt"), "w") as f:
        f.write("\n".join(MACRO_CATEGORIES) + "\n")
    print(f"Blinded sheet: {len(sheet)} topics (RobBERT + Qwen3, shuffled) -> "
          f"{OUT_DIR}/blinded_topics_for_labeling.csv; key -> {OUT_DIR}/blinded_key.csv")
    print("English top words in <angle brackets> have no translation yet "
          "(translate.py or by hand).")


# ============================================================
# collect / provisional
# ============================================================
def validate_labels(df, source):
    df["Label"] = df["Label"].astype(str).str.strip().replace({
        "C": "Clinical", "c": "Clinical", "N": "Non-Clinical", "n": "Non-Clinical",
        "Non-clinical": "Non-Clinical", "Nonclinical": "Non-Clinical", "NonClinical": "Non-Clinical"})
    bad = df[~df["Label"].isin(["Clinical", "Non-Clinical"])]
    if len(bad):
        raise ValueError(f"{len(bad)} topics in {source} without a valid Label "
                         f"(Clinical/Non-Clinical), e.g. {bad.head(3).to_dict('records')}")
    macro = df["Macro_Category"].fillna("").astype(str).str.strip()
    unknown = sorted(set(macro) - set(MACRO_CATEGORIES) - {""})
    if unknown:
        print(f"Warning: macro categories not in the list: {unknown}")
    return df


def write_labeled(labels, model_name, directory, out_dir):
    info = topic_table(model_name, directory)
    labeled = info.merge(labels, on="Topic", how="left", validate="one_to_one")
    missing = labeled["Label"].isna().sum()
    if missing:
        raise ValueError(f"{missing} {model_name} topics have no label.")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{model_name}_final_topic_info_labeled.csv")
    labeled.to_csv(path, index=False)
    print(f"{model_name}: {len(labeled)} labeled topics -> {path} "
          f"({labeled['Label'].value_counts().to_dict()})")
    return labeled


MERGED_OVERVIEW = os.path.join(MERGED_DIR, "review", "merged_topics_overview.csv")


def apply_direct_merged_labels(merged_labels, info):
    """If the merged topic info has its own 'Label' column (c/n, assigned to the merged topics
    directly; added by JZ on 5 Dec 2026), it replaces the label derived from the member topics.
    The derived label is kept as 'Label_from_members'. Topic descriptions from the clinician-
    reviewed overview become the Interpretation_Label (member interpretations are kept)."""
    if "Label" not in info.columns or info["Label"].isna().all():
        return merged_labels
    direct = validate_labels(info[["Topic", "Label"]].assign(Macro_Category=""),
                             "robbert_final_topic_info.csv (merged)")
    out = merged_labels.copy()
    out["Label_from_members"] = out["Label"]
    out["Label"] = out["Topic"].map(direct.set_index("Topic")["Label"])
    if out["Label"].isna().any():
        raise ValueError(f"Merged topics without a direct label: "
                         f"{out.loc[out['Label'].isna(), 'Topic'].tolist()}")
    if os.path.exists(MERGED_OVERVIEW):
        desc = pd.read_csv(MERGED_OVERVIEW).set_index("Merged_topic")["Topic_description"]
        out["Member_interpretations"] = out["Interpretation_Label"]
        out["Interpretation_Label"] = out["Topic"].map(desc).fillna(out["Interpretation_Label"])
    if "Greeting_or_Signature" in info.columns:
        out["Greeting_or_Signature"] = out["Topic"].map(info.set_index("Topic")["Greeting_or_Signature"]) \
            .fillna(out.get("Greeting_or_Signature", "no"))
    out["Label_source"] = "direct (merged topic)"
    print(f"merged: direct labels used ({out['Label'].value_counts().to_dict()}); "
          f"differ from member-derived label for "
          f"{(out['Label_from_members'].notna() & (out['Label'] != out['Label_from_members'])).sum()} topics")
    return out


def derive_merged(robbert_labels, out_dir, review_dir):
    """Label merged topics from their member (base) topics."""
    mapping = pd.read_csv(os.path.join(MERGED_DIR, "robbert_topic_mapping.csv"))
    mapping = mapping[mapping["base_topic"] != -1]
    members = mapping.merge(robbert_labels, left_on="base_topic", right_on="Topic", how="left")
    rows, mixed = [], []
    for merged_topic, g in members.groupby("merged_topic"):
        labels = sorted(g["Label"].dropna().unique())
        size = g.set_index("base_topic")["Count_base"] if "Count_base" in g else None
        main = g.iloc[0] if size is None else g.loc[g["base_topic"] == size.idxmax()].iloc[0]
        label = labels[0] if len(labels) == 1 else "Clinical"   # conservative for mixed groups
        if len(labels) > 1:
            mixed.append({"merged_topic": merged_topic,
                          "member_topics": " ".join(map(str, g["base_topic"])),
                          "member_labels": " | ".join(f"{t}:{l}" for t, l in zip(g["base_topic"], g["Label"])),
                          "member_interpretations": " | ".join(g["Interpretation_Label"].astype(str))})
        macros = g["Macro_Category"].dropna().astype(str)
        rows.append({
            "Topic": merged_topic,
            "Interpretation_Label": " / ".join(dict.fromkeys(g["Interpretation_Label"].astype(str))),
            "Label": label,
            "Label_mixed_members": len(labels) > 1,
            "Macro_Category": macros.mode().iat[0] if len(macros) else "",
            "Greeting_or_Signature": "yes" if (g["Greeting_or_Signature"].astype(str).str.lower() == "yes").all() else "no",
            "Member_topics": " ".join(map(str, g["base_topic"])),
            "Rationale": "",
        })
    merged_labels = pd.DataFrame(rows)
    info = topic_table("robbert", MERGED_DIR)
    merged_labels = apply_direct_merged_labels(merged_labels, info)
    info = info.drop(columns=[c for c in ("Label", "Greeting_or_Signature") if c in info.columns])
    labeled = info.merge(merged_labels, on="Topic", how="left", validate="one_to_one")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "robbert_final_topic_info_labeled.csv")
    labeled.to_csv(path, index=False)
    pd.DataFrame(mixed).to_csv(os.path.join(review_dir, "merged_topics_with_mixed_labels.csv"), index=False)
    print(f"merged: {len(labeled)} topics -> {path}; {len(mixed)} merged topics with mixed member "
          f"labels (labeled Clinical; review {review_dir}/merged_topics_with_mixed_labels.csv)")


def collect(args, provisional=False):
    if provisional:
        out = {"robbert": "results/provisional/robbert", "qwen3": "results/provisional/qwen3",
               "merged": "results/provisional/robbert_merged"}
        review_dir = "results/provisional"
        per_model = {}
        for model_name in MODELS:
            t = pd.read_csv(os.path.join(OUT_DIR, f"{model_name}_topics_for_labeling.csv"))
            t["Interpretation_Label"] = t["Suggested_Interpretation"]
            t["Label"] = t["Suggested_Label"]
            t["Macro_Category"] = t["Suggested_Macro_Category"]
            t["Greeting_or_Signature"] = np.where(t["Macro_Category"] == "Social remarks", "yes", "no")
            t["Rationale"] = "PROVISIONAL: transferred from previous submission (overlap " + \
                             t["Suggestion_overlap"].astype(str) + ")"
            per_model[model_name] = validate_labels(t[["Topic"] + LABEL_COLUMNS].copy(), model_name)
        os.makedirs(review_dir, exist_ok=True)
        with open(os.path.join(review_dir, "README.txt"), "w") as f:
            f.write("PROVISIONAL labels transferred automatically from the previous submission's "
                    "topic labels.\nFor testing the pipeline only. Do NOT report these numbers.\n")
    else:
        out = {"robbert": MODELS["robbert"], "qwen3": MODELS["qwen3"], "merged": MERGED_DIR}
        review_dir = OUT_DIR
        filled = pd.read_csv(args.labeled)
        key = pd.read_csv(os.path.join(OUT_DIR, "blinded_key.csv"))
        filled = validate_labels(filled.merge(key, on="Code", how="left", validate="one_to_one"),
                                 args.labeled)
        per_model = {m: g[["Topic"] + LABEL_COLUMNS].copy() for m, g in filled.groupby("model")}

    labeled = {m: write_labeled(per_model[m], m, MODELS[m], out[m]) for m in MODELS}
    rob = labeled["robbert"].rename(columns={count_column(labeled["robbert"]): "Count_base"})
    if provisional:
        derive_merged(rob[["Topic", "Count_base"] + LABEL_COLUMNS], out["merged"], review_dir)
    else:  # merged labels from the member topics and the merge config
        import subprocess, sys
        subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "label_merged_topics.py"),
                        "--dir", MERGED_DIR], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="step", required=True)
    c = sub.add_parser("create")
    c.add_argument("--seed", type=int, default=2026, help="Shuffling seed of the blinded sheet.")
    k = sub.add_parser("collect")
    k.add_argument("--labeled", required=True, help="The filled blinded sheet (CSV).")
    sub.add_parser("provisional")
    args = p.parse_args()
    if args.step == "create":
        create(args)
    else:
        collect(args, provisional=args.step == "provisional")


if __name__ == "__main__":
    main()
