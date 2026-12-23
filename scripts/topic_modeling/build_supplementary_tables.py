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
  S4a/S4b      workflow scenarios (RobBERT, merged RobBERT, Qwen3): share of exclusively
               Non-Clinical messages and validation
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

Every sheet has a title and a legend above the table, readable column names and rounded
numbers (META, present()); a Contents sheet lists the tables. With --compare, every sheet is
compared cell by cell with an existing workbook of the same layout, so you can check that a
rerun reproduces the published tables.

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
    """The tables as computed (raw column names); present() turns them into the published sheets."""
    sheets = {
        "S1 Grid search": pd.read_csv(f"{R}/model_comparison/model_comparison_revision.csv")
        .drop(columns=["run_id", "source_file"], errors="ignore"),
        "S2a Seeds topics": seed_topics_sheet(),
        "S2b Seeds pairwise": seed_pairs_sheet(),
        "S3a RobBERT topics": topics_sheet(f"{R}/robbert/robbert_final_topic_info_labeled.csv"),
        "S3b Merged topics": topics_sheet(f"{MERGED}/robbert_final_topic_info_labeled.csv", merged=True),
        "S3c Qwen3 topics": topics_sheet(f"{R}/qwen3/qwen3_final_topic_info_labeled.csv"),
    }
    wf = [pd.read_csv(f"{R}/{d}/message_analysis/workflow_sensitivity.csv").assign(model=d)
          for d in MODELS]
    sheets["S4a Workflow scenarios"] = pd.concat(wf, ignore_index=True)
    sv = pd.read_csv(f"{R}/validation/validation_metrics_scenarios.csv")
    sv = sv[sv["model"].isin(MODELS)]
    sheets["S4b Scenario validation"] = sv.sort_values(
        "model", key=lambda m: m.map(MODELS.index), kind="stable").reset_index(drop=True)
    sheets["S5 Co-occurrence"] = pd.read_csv(
        f"{R}/robbert/message_analysis/topic_cooccurrence_pairs.csv")
    sheets["S6 Merged topics"] = merged_overview_sheet()
    return sheets


# ---------------------------------------------------------------------------
# Presentation: titles, legends, readable column names, rounding
# ---------------------------------------------------------------------------
MODELS = ["robbert", "robbert_merged", "qwen3"]
MODEL_NAMES = {"robbert": "RobBERT", "robbert_merged": "RobBERT, merged topics", "qwen3": "Qwen3"}
SCENARIO_NAMES = {"primary": "Primary analysis",
                  "prescriptions_administrative": "Prescriptions Non-Clinical",
                  "result_inquiries_clinical": "Result inquiries Clinical",
                  "both": "Both changes"}
LEVEL_NAMES = {"sentence": "Sentence", "message": "Message",
               "message_from_sentences": "Message, from the sentence reference"}
DROP = {"host"}   # server names, not reported

# Formats: int, dec3 (3 decimals), pct1 / pct2 (already a percentage), frac_pct1 (proportion -> %)
FORMATS = {"int": "0", "dec3": "0.000", "pct1": "0.0", "pct2": "0.00", "frac_pct1": "0.0"}

TOPIC_COLUMNS = [
    ("Code", "Code", None), ("Topic", "Topic", "int"),
    ("Interpretation_Label", "Topic description", None), ("Label", "Label", None),
    ("Greeting_or_Signature", "Greeting or signature topic", None),
    ("Member_topics", "Member topics (Table S3a)", None),
    ("Sentences", "Sentences", "int"), ("Sentences_%", "Sentences (%)", "pct2"),
    ("Messages", "Messages", "int"), ("Top_words_NL", "Top 10 words (Dutch)", None),
    ("Top_words_source", "Source of the top words", None),
]
TOPIC_LEGEND = [
    "Code: C1, C2, … = Clinical topics and N1, N2, … = Non-Clinical topics, numbered by number of "
    "sentences (as in the Results). Greeting and signature topics have no code.",
    "Label: Clinical (requires review by an IBD clinician) or Non-Clinical.",
    "Greeting or signature topic: yes = greetings, thanks, acknowledgements, sign-offs or sender contact "
    "details. These topics keep their label, but are not included in the visualization, the topic "
    "ranking or the co-occurrence counts.",
    "Sentences: number of sentences in the topic, including repeated sentences; Sentences (%): share "
    "of all sentences. Messages: number of messages with at least one sentence in the topic.",
    "Top 10 words: the 10 words with the highest c-TF-IDF weight in the topic.",
]
SCENARIO_LEGEND = (
    "Scenarios: Primary analysis = the topic labels as published; Prescriptions Non-Clinical = "
    "prescription and pharmacy topics relabeled Non-Clinical (prescription requests handled "
    "administratively); Result inquiries Clinical = result-inquiry topics relabeled Clinical "
    "(inquiries about test results need clinical interpretation); Both changes = both relabelings.")
ARI_NMI = "ARI, adjusted Rand index; NMI, normalized mutual information (1 = identical topic assignments)."

META = {
    "S1 Grid search": dict(
        title="Table S1. Grid search: topic quality of all 450 hyperparameter configurations "
              "(225 per embedding model, UMAP seed 42)",
        legend=["Assignment rate: share of unique sentences assigned to a topic rather than left as "
                "outliers. Topic diversity: share of unique words among the top 10 words of all "
                "topics. C_V and NPMI: coherence of the top words of each topic (Appendix A.2).",
                "NPMI, normalized pointwise mutual information."],
        columns=[("model_name", "Embedding model", None),
                 ("min_cluster_size", "HDBSCAN min_cluster_size", "int"),
                 ("n_components", "UMAP n_components", "int"),
                 ("n_neighbors", "UMAP n_neighbors", "int"), ("seed", "UMAP seed", "int"),
                 ("number_of_topics", "Number of topics", "int"),
                 ("doc_assignment_pct", "Assignment rate (%)", "frac_pct1"),
                 ("diversity_score", "Topic diversity", "dec3"),
                 ("c_v_score", "C_V coherence", "dec3"), ("npmi", "NPMI coherence", "dec3")]),
    "S2a Seeds topics": dict(
        title="Table S2a. Seed stability: the selected configurations refitted with 10 UMAP seeds, "
              "and with seed 42 on another processor type, compared with the primary models",
        legend=["Analysis: Seed stability = 10 UMAP seeds on the processor type of the primary fit; "
                "Hardware check (seed 42) = seed 42 refitted on an AMD EPYC 7F72 processor.",
                "Assignment rate: share of unique sentences assigned to a topic before outlier "
                "reassignment. Before outlier reassignment, the outliers count as one group.",
                ARI_NMI],
        columns=[("model", "Embedding model", None), ("analysis", "Analysis", None),
                 ("seed", "UMAP seed", "int"), ("processor", "Processor", None),
                 ("threads", "Threads", "int"), ("number_of_topics", "Number of topics", "int"),
                 ("doc_assignment_pct", "Assignment rate (%)", "frac_pct1"),
                 ("ari_vs_primary_model", "ARI with the primary model, before outlier reassignment", "dec3"),
                 ("nmi_vs_primary_model", "NMI with the primary model, before outlier reassignment", "dec3"),
                 ("ari_vs_primary_model_reduced", "ARI with the primary model, after outlier reassignment", "dec3"),
                 ("nmi_vs_primary_model_reduced", "NMI with the primary model, after outlier reassignment", "dec3")]),
    "S2b Seeds pairwise": dict(
        title="Table S2b. Seed stability: agreement between every pair of the 10 UMAP seeds",
        legend=["All sentences: all unique sentences before outlier reassignment, with the outliers "
                "as one group. Assigned in both: unique sentences assigned to a topic (not outliers) "
                "with both seeds. After reassignment: all unique sentences after outlier reassignment.",
                ARI_NMI],
        columns=[("model", "Embedding model", None), ("seed_a", "Seed A", "int"),
                 ("seed_b", "Seed B", "int"),
                 ("ari_all", "ARI, all sentences", "dec3"), ("nmi_all", "NMI, all sentences", "dec3"),
                 ("ari_non_outlier", "ARI, assigned in both", "dec3"),
                 ("nmi_non_outlier", "NMI, assigned in both", "dec3"),
                 ("ari_reduced", "ARI, after reassignment", "dec3"),
                 ("nmi_reduced", "NMI, after reassignment", "dec3")]),
    "S3a RobBERT topics": dict(
        title="Table S3a. The 151 RobBERT topics (main analysis; after outlier reassignment)",
        legend=TOPIC_LEGEND, columns=TOPIC_COLUMNS),
    "S3b Merged topics": dict(
        title="Table S3b. The 80 merged RobBERT topics (sensitivity analysis, Appendix E)",
        legend=TOPIC_LEGEND + ["Member topics: the RobBERT topics (Table S3a) that form the merged "
                               "topic. Top 10 words re-fitted on the merged topics."],
        columns=TOPIC_COLUMNS),
    "S3c Qwen3 topics": dict(
        title="Table S3c. The 174 Qwen3 topics (after outlier reassignment)",
        legend=TOPIC_LEGEND, columns=TOPIC_COLUMNS),
    "S4a Workflow scenarios": dict(
        title="Table S4a. Workflow scenarios: messages with only Non-Clinical topics when "
              "workflow-dependent topics are relabeled",
        legend=[SCENARIO_LEGEND,
                "Relabeled topics: topic number → new label (C, Clinical; N, Non-Clinical).",
                "Messages: messages with at least one analyzed sentence."],
        columns=[("model", "Model", None), ("scenario", "Scenario", None),
                 ("description", "Description", None),
                 ("relabeled_topics", "Relabeled topics", None),
                 ("n_exclusively_non_clinical", "Messages with only Non-Clinical topics", "int"),
                 ("n_messages", "Messages", "int"),
                 ("pct_exclusively_non_clinical", "Messages with only Non-Clinical topics (%)", "pct1")]),
    "S4b Scenario validation": dict(
        title="Table S4b. Validation of the Clinical/Non-Clinical labels against the reference "
              "standards, per workflow scenario",
        legend=[SCENARIO_LEGEND,
                "Level: Sentence = sentence reference vs. the label of each sentence's topic; Message "
                "= clinicians' message labels vs. the message rule (Clinical if at least one sentence "
                "is in a Clinical topic); Message, from the sentence reference = the sentence reference "
                "aggregated to messages with the same rule.",
                "Clinical is the positive class: TP, Clinical in reference and model; FP, Non-Clinical "
                "in the reference but Clinical in the model; FN, Clinical in the reference but "
                "Non-Clinical in the model; TN, Non-Clinical in both.",
                "95% CI (Wilson): Wilson score interval. 95% CI (bootstrap): cluster bootstrap that "
                "resamples messages (2,000 replicates).",
                "PPV, positive predictive value; NPV, negative predictive value; CI, confidence interval.",
                "Reference items not matched: reference sentences without a matching sentence (sentence "
                "level). Reference messages without analyzed sentences: message level."],
        columns=[("model", "Model", None), ("level", "Level", None), ("scenario", "Scenario", None),
                 ("n", "Items evaluated", "int"), ("TP", "TP", "int"), ("FP", "FP", "int"),
                 ("FN", "FN", "int"), ("TN", "TN", "int"),
                 ("sensitivity", "Sensitivity", "dec3"), ("specificity", "Specificity", "dec3"),
                 ("ppv", "PPV", "dec3"), ("npv", "NPV", "dec3"), ("f1", "F1", "dec3"),
                 ("accuracy", "Accuracy", "dec3"), ("kappa", "Cohen's kappa", "dec3"),
                 ("prevalence_clinical", "Clinical in the reference (%)", "frac_pct1"),
                 ("pct_predicted_non_clinical", "Predicted Non-Clinical (%)", "frac_pct1")]
                + [(f"{m}_{kind}_{end}", f"{name}, 95% CI {'lower' if end == 'lo' else 'upper'} "
                    f"({'Wilson' if kind == 'wilson' else 'bootstrap'})", "dec3")
                   for kind, ms in (("wilson", ("sensitivity", "specificity", "ppv", "npv", "accuracy")),
                                    ("boot", ("sensitivity", "specificity", "ppv", "npv", "f1",
                                              "accuracy", "kappa")))
                   for m in ms
                   for name in [{"ppv": "PPV", "npv": "NPV", "f1": "F1", "kappa": "Cohen's kappa"}
                                .get(m, m.capitalize())]
                   for end in ("lo", "hi")]
                + [("n_reference", "Reference items", "int"),
                   ("n_unmatched", "Reference items not matched", "int"),
                   ("n_without_analysed_sentence", "Reference messages without analyzed sentences", "int")]),
    "S5 Co-occurrence": dict(
        title="Table S5. Co-occurrence of the 151 RobBERT topics in messages (greeting and signature "
              "topics left out)",
        legend=["Each row is a pair of topics (A, B) that occur in at least one message together. "
                "Messages with both topics: messages with at least one sentence in each topic.",
                "Code, topic, description and label as in Table S3a."],
        columns=[("code_a", "Code A", None), ("topic_a", "Topic A", "int"),
                 ("interpretation_a", "Topic description A", None), ("label_a", "Label A", None),
                 ("code_b", "Code B", None), ("topic_b", "Topic B", "int"),
                 ("interpretation_b", "Topic description B", None), ("label_b", "Label B", None),
                 ("n_messages", "Messages with both topics", "int")]),
    "S6 Merged topics": dict(
        title="Table S6. The 80 merged RobBERT topics and their member topics",
        legend=["Theme: the theme in Figure S1. Type: merged group (two or more topics) or single "
                "topic (unchanged).",
                "Member topic words: the top 4 words of each member topic (Dutch).",
                "Note on the label: why a merged topic whose member topics differ in label or flag "
                "got its label or flag."],
        columns=[("Merged_topic", "Merged topic", "int"), ("Theme", "Theme", None),
                 ("Topic_description", "Topic description", None), ("Label", "Label", None),
                 ("Greeting_or_Signature", "Greeting or signature topic", None),
                 ("Type", "Type", None), ("N_base_topics", "Number of member topics", "int"),
                 ("Base_topics", "Member topics", None), ("Sentences", "Sentences", "int"),
                 ("Sentences_pct", "Sentences (%)", "pct2"), ("Messages", "Messages", "int"),
                 ("Base_topic_descriptions", "Member topic descriptions", None),
                 ("Base_topic_labels", "Member topic labels", None),
                 ("Base_topic_words", "Member topic words", None),
                 ("Label_note", "Note on the label", None)]),
}


def present(name, df):
    """Published version of a sheet: selected columns, readable names and values, rounded numbers.
    Returns (dataframe, {header: format})."""
    cols = [c for c in META[name]["columns"] if c[0] in df.columns]
    unknown = set(df.columns) - {c[0] for c in cols} - DROP
    if unknown:
        raise ValueError(f"{name}: columns without a published name: {sorted(unknown)}")
    out, fmt = pd.DataFrame(index=df.index), {}
    for raw, header, f in cols:
        v = df[raw]
        if raw in ("model", "model_name"):
            v = v.map(lambda m: MODEL_NAMES.get(m, m))
        elif raw == "scenario":
            v = v.map(lambda s: SCENARIO_NAMES.get(s, s))
        elif raw == "level":
            v = v.map(lambda s: LEVEL_NAMES.get(s, s))
        elif raw == "relabeled_topics":
            v = v.fillna("").str.replace("->", " → ").str.split().map(
                lambda t: ", ".join(" ".join(t[i:i + 3]) for i in range(0, len(t), 3)))
        if f == "int":
            v = v.round().astype("Int64")
        elif f == "dec3":
            v = v.astype(float).round(3)
        elif f == "frac_pct1":
            v = (100 * v.astype(float)).round(1)
        elif f in ("pct1", "pct2"):
            v = v.astype(float).round(int(f[-1]))
        out[header] = v
        if f:
            fmt[header] = FORMATS[f]
    return out.reset_index(drop=True), fmt


def rich(text, bold=False):
    """Text with C_V written as C with a subscript V."""
    from openpyxl.cell.rich_text import CellRichText, TextBlock
    from openpyxl.cell.text import InlineFont
    if "C_V" not in text:
        return text
    base, sub = InlineFont(b=bold), InlineFont(b=bold, vertAlign="subscript")
    parts = text.split("C_V")
    blocks = []
    for i, part in enumerate(parts):
        if i > 0:
            blocks.append(TextBlock(sub, "V"))
        part = part + ("C" if i < len(parts) - 1 else "")
        if part:
            blocks.append(TextBlock(base, part))
    return CellRichText(blocks)


def header_row(name):
    """1-based row of the column names: title, legend lines, one empty row."""
    return 2 + len(META[name]["legend"]) + 1


def write_workbook(sheets, path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    wb = Workbook()
    toc = wb.active
    toc.title = "Contents"
    toc["A1"] = "Supplementary Tables S1–S6"
    toc["A1"].font = Font(bold=True, size=12)
    toc.append([])
    toc.append(["Sheet", "Table"])
    for c in toc[3]:
        c.font = Font(bold=True)
    for name in sheets:
        toc.append([name, META[name]["title"]])
    toc.column_dimensions["A"].width = 26
    toc.column_dimensions["B"].width = 120

    for name, raw in sheets.items():
        df, fmt = present(name, raw)
        ws = wb.create_sheet(name)
        ws["A1"] = META[name]["title"]
        ws["A1"].font = Font(bold=True, size=12)
        for i, line in enumerate(META[name]["legend"], start=2):
            ws.cell(row=i, column=1, value=rich(line)).font = Font(size=9)
        h = header_row(name)
        for j, col in enumerate(df.columns, start=1):
            c = ws.cell(row=h, column=j, value=rich(col, bold=True))
            c.font = Font(bold=True)
            c.fill = PatternFill("solid", fgColor="EDEDED")
            c.border = Border(bottom=Side(style="thin"))
            c.alignment = Alignment(wrap_text=True, vertical="bottom")
        for i, row in enumerate(df.itertuples(index=False), start=h + 1):
            for j, v in enumerate(row, start=1):
                if pd.isna(v):
                    continue
                c = ws.cell(row=i, column=j, value=v.item() if hasattr(v, "item") else v)
                if df.columns[j - 1] in fmt:
                    c.number_format = fmt[df.columns[j - 1]]
        for j, col in enumerate(df.columns, start=1):
            longest = df[col].astype(str).str.len().quantile(0.9) if len(df) else 0
            ws.column_dimensions[get_column_letter(j)].width = max(8, min(60, max(len(col) * 0.6, longest + 2)))
        ws.freeze_panes = ws.cell(row=h + 1, column=1)
    wb.save(path)


def same(a, b):
    def empty(x):
        return pd.isna(x) or (isinstance(x, str) and not x.strip())
    if empty(a) and empty(b):
        return True
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
        return bool(np.isclose(float(a), float(b), rtol=1e-6, atol=1e-9))
    return str(a).strip() == str(b).strip()


def compare(sheets, path):
    """Compare the published sheets with those of an existing workbook of the same layout."""
    ok = True
    for name, raw in sheets.items():
        new, _ = present(name, raw)
        new.columns = [c.replace("C_V", "CV") for c in new.columns]   # rich text reads back as "CV"
        try:
            old = pd.read_excel(path, sheet_name=name, header=header_row(name) - 1)
        except ValueError:
            print(f"{name}: not in {path}")
            ok = False
            continue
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
    write_workbook(sheets, args.output)
    print(f"Saved {args.output}")
    if args.compare:
        compare(sheets, args.compare)


if __name__ == "__main__":
    main()
