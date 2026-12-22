#!/usr/bin/env python3
"""
Validation of the topic-derived Clinical / Non-Clinical labels against human
reference annotations.

Positive class = Clinical ("requires review by an IBD clinician").
For every model (e.g. RobBERT, merged RobBERT, Qwen3) and level it reports the
confusion matrix (TP, FP, FN, TN), sensitivity, specificity, PPV, NPV, F1,
accuracy and Cohen's kappa, with 95% Wilson confidence intervals (and,
optionally, 95% cluster-bootstrap intervals that resample messages).

Levels
  sentence           reference sentence labels vs. the label of each sentence's topic
  message            clinician message labels vs. the message rule:
                     Clinical if >= 1 sentence of the message is in a Clinical topic
  message_from_sentences
                     the sentence reference aggregated to messages with the same rule
                     (only the annotated sentences of each message are used)

Matching the reference to the model
  --match-on id (used for the paper, see scripts/run_pipeline.sh): the sentence reference
  (data/annotations/new_reference_set.csv) already uses the sentence_ids of the revised
  sentence split (transfer_reference_annotations.py), so no text is needed.
  --match-on text (needs --sentences-file, i.e. the sentence text): a reference sentence
  gets the topic of the identical sentence (after normalising case, whitespace and
  placeholders), otherwise of the best-overlapping sentence of the same message.
  Unmatched sentences are written WITH TEXT to <output-dir>/unmatched_reference_sentences.csv
  (ignored by git); topics for them can be passed with --extra-assignments.

Outliers (only for models that still contain topic -1): --outlier-policy
  clinical (default, conservative: unassigned text goes to a clinician),
  non-clinical, or exclude.

Usage (from the repository root):
  python scripts/topic_modeling/evaluate_triage.py \
    --sentences-file data/clustering/sentences_for_topic_modeling.csv \
    --sentence-reference data/annotations/sentence_annotations_final.csv \
        --sentence-label-column Final_Annotations \
    --message-reference data/annotations/message_annotations_final.csv \
        --message-label-column Final_Label \
    --model robbert results/robbert/robbert_final_document_info.csv \
                    results/robbert/robbert_final_topic_info_labeled.csv \
    --model robbert_merged results/robbert_merged/robbert_final_document_info.csv \
                    results/robbert_merged/robbert_final_topic_info_labeled.csv \
    --model qwen3 results/qwen3/qwen3_final_document_info.csv \
                    results/qwen3/qwen3_final_topic_info_labeled.csv \
    --seed-model robbert results/seed_stability/intel/robbert \
                    results/robbert/robbert_document_info_reduced.csv \
                    results/robbert/robbert_final_topic_info_labeled.csv \
    --bootstrap 2000 --output-dir results/validation
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import cohen_kappa_score

CLINICAL, NON_CLINICAL = "Clinical", "Non-Clinical"
LABEL_MAP = {
    "clinical": CLINICAL, "c": CLINICAL, "medical": CLINICAL, "m": CLINICAL,
    "requires clinical review": CLINICAL, "clinical review": CLINICAL, "specialist": CLINICAL,
    "non-clinical": NON_CLINICAL, "nonclinical": NON_CLINICAL, "non clinical": NON_CLINICAL,
    "n": NON_CLINICAL, "non-medical": NON_CLINICAL, "a": NON_CLINICAL,
    "administrative": NON_CLINICAL, "administrative handling": NON_CLINICAL,
}
PLACEHOLDER = re.compile(r"\[[a-z]+(?:_[a-z]+)*\]", re.IGNORECASE)


# ============================================================
# Arguments
# ============================================================
def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", nargs=3, action="append", default=[],
                   metavar=("NAME", "DOCUMENT_INFO", "TOPIC_LABELS"),
                   help="Final document info (all sentences) and labeled topic info of a model.")
    p.add_argument("--seed-model", nargs=4, action="append", default=[],
                   metavar=("NAME", "SEED_DIR", "REFERENCE_DOC_INFO_REDUCED", "TOPIC_LABELS"),
                   help="Seed-stability outputs of a model; labels are transferred from the "
                        "primary model (its outlier-reduced, per-unique-sentence document info).")
    p.add_argument("--sentences-file", default=None,
                   help="data/clustering/sentences_for_topic_modeling.csv (with text), for text "
                        "matching and to give duplicate sentences their topic.")
    p.add_argument("--sentence-reference", default=None)
    p.add_argument("--sentence-label-column", default="Final_Annotations")
    p.add_argument("--message-reference", default=None)
    p.add_argument("--message-label-column", default="Final_Label")
    p.add_argument("--message-id-map", default=None,
                   help="CSV with columns reference_message_id,message_id if the reference uses "
                        "other message ids than the document info.")
    p.add_argument("--match-on", choices=["text", "id", "crosswalk"], default=None,
                   help="How reference sentences are matched (default: crosswalk if --crosswalk, "
                        "else text if --sentences-file).")
    p.add_argument("--crosswalk", default=None,
                   help="reference_sentence_crosswalk.csv from map_reference_ids.py "
                        "(old sentence_id -> new sentence_id and message_id).")
    p.add_argument("--extra-assignments", nargs=2, action="append", default=[],
                   metavar=("NAME", "CSV"),
                   help="Topics for unmatched reference sentences (ref_index, Topic).")
    p.add_argument("--outlier-policy", choices=["clinical", "non-clinical", "exclude"],
                   default="clinical")
    p.add_argument("--empty-message-policy", choices=["exclude", "clinical", "non-clinical"],
                   default="exclude",
                   help="Reference messages without any analysed sentence (all sentences were too "
                        "short): leave out (default), or route to clinician / administration.")
    p.add_argument("--scenarios", default="config/workflow_scenarios.json")
    p.add_argument("--bootstrap", type=int, default=0,
                   help="Cluster-bootstrap replicates (resampling messages); 0 = Wilson CIs only.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="results/validation")
    args = p.parse_args()
    if args.match_on is None:
        args.match_on = "crosswalk" if args.crosswalk else ("text" if args.sentences_file else "id")
    return args


# ============================================================
# Metrics
# ============================================================
def wilson(k, n, alpha=0.05):
    if n == 0:
        return (np.nan, np.nan)
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def confusion(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    return dict(TP=int(np.sum(y_true & y_pred)), FP=int(np.sum(~y_true & y_pred)),
                FN=int(np.sum(y_true & ~y_pred)), TN=int(np.sum(~y_true & ~y_pred)))


def point_metrics(c):
    tp, fp, fn, tn = c["TP"], c["FP"], c["FN"], c["TN"]
    n = tp + fp + fn + tn
    div = lambda a, b: a / b if b else np.nan  # noqa: E731
    sens, ppv = div(tp, tp + fn), div(tp, tp + fp)
    return {
        "sensitivity": sens, "specificity": div(tn, tn + fp), "ppv": ppv, "npv": div(tn, tn + fn),
        "f1": div(2 * sens * ppv, sens + ppv) if not np.isnan(sens) and not np.isnan(ppv) else np.nan,
        "accuracy": div(tp + tn, n), "prevalence_clinical": div(tp + fn, n),
        "pct_predicted_non_clinical": div(fn + tn, n),
    }


def evaluate(y_true, y_pred, clusters=None, n_boot=0, rng=None):
    c = confusion(y_true, y_pred)
    m = point_metrics(c)
    y_true_a, y_pred_a = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    m["kappa"] = (cohen_kappa_score(y_true_a, y_pred_a)
                  if len(set(y_true_a)) > 1 or len(set(y_pred_a)) > 1 else np.nan)
    out = {"n": len(y_true_a), **c, **m}
    # Wilson intervals
    tp, fp, fn, tn = c["TP"], c["FP"], c["FN"], c["TN"]
    for name, (k, n) in {"sensitivity": (tp, tp + fn), "specificity": (tn, tn + fp),
                         "ppv": (tp, tp + fp), "npv": (tn, tn + fn),
                         "accuracy": (tp + tn, tp + fp + fn + tn)}.items():
        out[f"{name}_wilson_lo"], out[f"{name}_wilson_hi"] = wilson(k, n)
    # Cluster bootstrap (resample messages): accounts for sentences of one message being correlated
    if n_boot and clusters is not None and rng is not None:
        clusters = np.asarray(clusters)
        uniq, inv = np.unique(clusters, return_inverse=True)
        idx_by_cluster = [np.where(inv == i)[0] for i in range(len(uniq))]
        boots = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(uniq), len(uniq))
            idx = np.concatenate([idx_by_cluster[i] for i in pick])
            bm = point_metrics(confusion(y_true_a[idx], y_pred_a[idx]))
            bm["kappa"] = cohen_kappa_score(y_true_a[idx], y_pred_a[idx])
            boots.append(bm)
        boots = pd.DataFrame(boots)
        for col in ["sensitivity", "specificity", "ppv", "npv", "f1", "accuracy", "kappa"]:
            out[f"{col}_boot_lo"], out[f"{col}_boot_hi"] = np.nanpercentile(boots[col], [2.5, 97.5])
    return out


# ============================================================
# Loading
# ============================================================
def to_label(series, source):
    mapped = series.astype(str).str.strip().str.lower().map(LABEL_MAP)
    bad = series[mapped.isna() & series.notna()].unique()
    if len(bad):
        raise ValueError(f"Unknown labels in {source}: {bad[:10]} (extend LABEL_MAP)")
    return mapped


def normalise_text(s):
    s = PLACEHOLDER.sub(" ", str(s)).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_topic_labels(path):
    labels = pd.read_csv(path)
    labels["Label"] = to_label(labels["Label"], path)
    for col in ("Interpretation_Label", "Macro_Category"):
        labels[col] = labels.get(col, pd.Series("", index=labels.index)).fillna("").astype(str)
    return labels


def full_topic_series(doc_info_path, sentences):
    """Topic per sentence_id for ALL sentences (duplicates get the topic of their text)."""
    doc = pd.read_csv(doc_info_path, usecols=lambda c: c in {"sentence_id", "message_id", "Topic"})
    topic = doc.set_index("sentence_id")["Topic"]
    if sentences is not None:
        s = sentences[["sentence_id", "sentence"]].copy()
        s["Topic"] = s["sentence_id"].map(topic)
        by_text = s.dropna(subset=["Topic"]).drop_duplicates("sentence").set_index("sentence")["Topic"]
        s["Topic"] = s["Topic"].fillna(s["sentence"].map(by_text))
        topic = s.set_index("sentence_id")["Topic"]
    return topic.astype("Int64")


def message_of_sentence(sentences, doc_info_path):
    if sentences is not None:
        return sentences.set_index("sentence_id")["message_id"]
    doc = pd.read_csv(doc_info_path, usecols=["sentence_id", "message_id"])
    return doc.set_index("sentence_id")["message_id"]


# ============================================================
# Matching reference sentences to current sentences
# ============================================================
def match_reference(ref, sentences, msg_map, out_dir):
    """Adds column 'sentence_id' (current corpus) and 'match_type' to the reference."""
    ref = ref.copy()
    ref["ref_index"] = np.arange(len(ref))
    cur = sentences.copy()
    cur["norm"] = cur["sentence"].map(normalise_text)
    first_id_of_text = cur.drop_duplicates("norm").set_index("norm")["sentence_id"]
    ref["norm"] = ref["sentence"].map(normalise_text)
    ref["sentence_id_new"] = ref["norm"].map(first_id_of_text)
    ref["match_type"] = np.where(ref["sentence_id_new"].notna(), "exact_text", "")

    # Fallback within the same message: containment or token overlap >= 0.6
    if "message_id" in ref.columns:
        ref_msg = ref["message_id"].map(msg_map).fillna(ref["message_id"]) if msg_map is not None \
            else ref["message_id"]
        by_msg = {m: g for m, g in cur.groupby("message_id")}
        for i in ref.index[ref["sentence_id_new"].isna()]:
            g = by_msg.get(ref_msg.at[i])
            if g is None:
                continue
            r = ref.at[i, "norm"]
            rt = set(r.split())
            best, best_score = None, 0.0
            for sid, c in zip(g["sentence_id"], g["norm"]):
                if not c:
                    continue
                if c in r or r in c:
                    score = min(len(c), len(r)) / max(len(c), len(r)) + 1  # prefer containment
                else:
                    ct = set(c.split())
                    score = len(rt & ct) / len(rt | ct) if rt | ct else 0
                if score > best_score:
                    best, best_score = sid, score
            if best is not None and best_score >= 0.6:
                ref.at[i, "sentence_id_new"] = best
                ref.at[i, "match_type"] = "within_message"
    ref.loc[ref["sentence_id_new"].isna(), "match_type"] = "unmatched"
    unmatched = ref[ref["match_type"] == "unmatched"]
    if len(unmatched):
        unmatched[["ref_index", "sentence"]].to_csv(
            os.path.join(out_dir, "unmatched_reference_sentences.csv"), index=False)
    print(f"Reference sentences matched: {ref['match_type'].value_counts().to_dict()}")
    return ref.drop(columns=["norm"])


# ============================================================
# Label assignment per model
# ============================================================
def topic_to_binary(topics, labels, outlier_policy):
    """1 = Clinical, 0 = Non-Clinical, NaN = excluded (outlier with policy 'exclude')."""
    lab = topics.map(labels.set_index("Topic")["Label"])
    if (topics == -1).any():
        fill = {"clinical": CLINICAL, "non-clinical": NON_CLINICAL, "exclude": np.nan}[outlier_policy]
        lab = lab.where(topics != -1, fill)
    if lab.isna().any() and outlier_policy != "exclude":
        missing = sorted(set(topics[lab.isna()].dropna().astype(int)))
        if missing:
            raise ValueError(f"Topics without label: {missing[:20]}")
    return lab.map({CLINICAL: 1, NON_CLINICAL: 0})


def scenario_labels(labels, scenarios_path):
    """{scenario name: relabeled topic-label table}; always contains 'primary'."""
    out = {"primary": labels}
    if not scenarios_path or not os.path.exists(scenarios_path):
        return out
    with open(scenarios_path) as f:
        scenarios = json.load(f)["scenarios"]
    for name, sc in scenarios.items():
        new = labels.copy()
        for rule in sc["relabel"]:
            sel = pd.Series(True, index=new.index)
            if "topics" in rule:
                sel &= new["Topic"].isin(rule["topics"])
            if "interpretation_regex" in rule:
                sel &= labels["Interpretation_Label"].str.contains(rule["interpretation_regex"],
                                                                   case=False, regex=True)
            if "from_label" in rule:
                sel &= labels["Label"] == rule["from_label"]
            if "macro_category" in rule:
                sel &= labels["Macro_Category"] == rule["macro_category"]
            new.loc[sel, "Label"] = rule["to"]
        out[name] = new
    return out


# ============================================================
# Evaluations
# ============================================================
def eval_sentence_level(name, topic_of_sentence, labels, ref, extra, args, rng):
    topics = ref["sentence_id_new"].map(topic_of_sentence)
    if extra is not None:
        topics = topics.fillna(ref["ref_index"].map(extra))
    keep = topics.notna()
    y_pred = topic_to_binary(topics[keep].astype(int), labels, args.outlier_policy)
    y_true = ref.loc[keep, "reference"].map({CLINICAL: 1, NON_CLINICAL: 0})
    ok = y_pred.notna() & y_true.notna()
    clusters = ref.loc[keep, "message_id"][ok] if "message_id" in ref.columns else None
    res = evaluate(y_true[ok].astype(int), y_pred[ok].astype(int), clusters,
                   args.bootstrap, rng)
    res.update(model=name, level="sentence", n_reference=len(ref), n_unmatched=int((~keep).sum()))
    detail = ref.loc[keep].assign(Topic=topics[keep].astype(int), predicted=y_pred, truth=y_true)
    return res, detail


def message_predictions(topic_of_sentence, msg_of_sentence, labels, args):
    df = pd.DataFrame({"Topic": topic_of_sentence, "message_id": msg_of_sentence}).dropna()
    df["clinical"] = topic_to_binary(df["Topic"].astype(int), labels, args.outlier_policy)
    return df.groupby("message_id")["clinical"].max()   # Clinical if any sentence is Clinical


def eval_message_level(name, pred_by_message, mref, args, rng):
    pred = mref["message_id_new"].map(pred_by_message)
    n_empty = int(pred.isna().sum())
    if args.empty_message_policy != "exclude":
        pred = pred.fillna(1 if args.empty_message_policy == "clinical" else 0)
    keep = pred.notna()
    y_true = mref.loc[keep, "reference"].map({CLINICAL: 1, NON_CLINICAL: 0})
    res = evaluate(y_true.astype(int), pred[keep].astype(int),
                   mref.loc[keep, "message_id_new"], args.bootstrap, rng)
    res.update(model=name, level="message", n_reference=len(mref),
               n_without_analysed_sentence=n_empty)
    detail = mref.loc[keep].assign(predicted=pred[keep], truth=y_true)
    return res, detail


def eval_message_from_sentences(name, sent_detail, args, rng):
    g = sent_detail.dropna(subset=["predicted", "truth"]).groupby("message_id")
    y_true, y_pred = g["truth"].max(), g["predicted"].max()
    res = evaluate(y_true.astype(int), y_pred.astype(int), None, args.bootstrap, rng)
    res.update(model=name, level="message_from_sentences", n_reference=len(y_true))
    return res


def transfer_labels(seed_topics, ref_topics, labels):
    """Label of each seed topic = label of the reference topic it overlaps most."""
    ct = pd.crosstab(pd.Series(seed_topics, name="seed"), pd.Series(ref_topics, name="ref"))
    best_ref = ct.idxmax(axis=1)
    lab = labels.set_index("Topic")["Label"]
    out = pd.DataFrame({"Topic": best_ref.index, "Label": best_ref.map(lab).values})
    out["Interpretation_Label"] = best_ref.map(labels.set_index("Topic")["Interpretation_Label"]).values
    out["Macro_Category"] = best_ref.map(labels.set_index("Topic")["Macro_Category"]).values
    return out


# ============================================================
# Main
# ============================================================
def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    sentences = None
    if args.sentences_file:
        sentences = pd.read_csv(args.sentences_file,
                                usecols=["message_id", "sentence_id", "sentence", "is_duplicate"])
        sentences["sentence"] = sentences["sentence"].fillna("").astype(str)
    msg_map = None
    if args.message_id_map:
        m = pd.read_csv(args.message_id_map)
        # accepts reference_message_crosswalk.csv (map_reference_ids.py) or a two-column map
        src = next(c for c in ["old_message_id", "reference_message_id"] if c in m.columns)
        dst = next(c for c in ["new_message_id", "message_id"] if c in m.columns)
        msg_map = m.dropna(subset=[dst]).set_index(src)[dst]

    # ---- reference sets
    ref = None
    if args.sentence_reference:
        ref = pd.read_csv(args.sentence_reference)
        ref["reference"] = to_label(ref[args.sentence_label_column], args.sentence_reference)
        ref = ref[ref["reference"].notna()].reset_index(drop=True)
        if args.match_on == "crosswalk":
            xw = pd.read_csv(args.crosswalk)
            if ref["sentence_id"].duplicated().any():
                raise ValueError("sentence_id is not unique in the reference; cannot use the crosswalk")
            xw = xw.dropna(subset=["old_sentence_id"]).set_index("old_sentence_id")
            ref["ref_index"] = np.arange(len(ref))
            ref["sentence_id_new"] = ref["sentence_id"].map(xw["new_sentence_id"])
            ref["match_type"] = ref["sentence_id"].map(xw["sentence_match"]).fillna("unmatched")
            ref["message_id"] = ref["sentence_id"].map(xw["new_message_id"])
            print(f"Reference sentences matched (crosswalk): "
                  f"{ref['match_type'].value_counts().to_dict()}")
        elif args.match_on == "text":
            if sentences is None:
                raise ValueError("--match-on text needs --sentences-file")
            ref = match_reference(ref, sentences, msg_map, args.output_dir)
            if msg_map is None or "message_id" not in ref.columns:
                ref["message_id"] = ref["sentence_id_new"].map(
                    sentences.set_index("sentence_id")["message_id"]).fillna(ref.get("message_id"))
        else:
            print("Matching reference sentences on sentence_id: only valid if the reference ids "
                  "come from the CURRENT preprocessing (check!).")
            ref["sentence_id_new"] = ref["sentence_id"]
            ref["ref_index"] = np.arange(len(ref))
        print(f"Sentence reference: {len(ref):,} sentences, "
              f"{ref['reference'].value_counts().to_dict()}")
    mref = None
    if args.message_reference:
        mref = pd.read_csv(args.message_reference)
        mref["reference"] = to_label(mref[args.message_label_column], args.message_reference)
        mref = mref[mref["reference"].notna()].reset_index(drop=True)
        mref["message_id_new"] = (mref["message_id"].map(msg_map).fillna(mref["message_id"])
                                  if msg_map is not None else mref["message_id"])
        print(f"Message reference: {len(mref):,} messages, {mref['reference'].value_counts().to_dict()}")

    extras = {name: pd.read_csv(path).set_index("ref_index")["Topic"]
              for name, path in args.extra_assignments}

    results, scenario_rows = [], []
    for name, doc_path, label_path in args.model:
        labels = load_topic_labels(label_path)
        topic_of_sentence = full_topic_series(doc_path, sentences)
        msg_of_sentence = message_of_sentence(sentences, doc_path).reindex(topic_of_sentence.index)
        for scen, scen_labels in scenario_labels(labels, args.scenarios).items():
            if ref is not None:
                r, detail = eval_sentence_level(name, topic_of_sentence, scen_labels, ref,
                                                extras.get(name), args, rng)
                r["scenario"] = scen
                (results if scen == "primary" else scenario_rows).append(r)
                r2 = eval_message_from_sentences(name, detail, args, rng)
                r2["scenario"] = scen
                (results if scen == "primary" else scenario_rows).append(r2)
                if scen == "primary":
                    keep = [c for c in ["ref_index", "message_id", "sentence_id_new", "match_type",
                                        "Topic", "truth", "predicted"] if c in detail.columns]
                    detail[keep].to_csv(os.path.join(args.output_dir,
                                                     f"{name}_sentence_predictions.csv"), index=False)
            if mref is not None:
                pred = message_predictions(topic_of_sentence, msg_of_sentence, scen_labels, args)
                r, detail = eval_message_level(name, pred, mref, args, rng)
                r["scenario"] = scen
                (results if scen == "primary" else scenario_rows).append(r)
                if scen == "primary":
                    # Error analysis: messages clinicians judged clinical, model not
                    fn = detail[(detail["truth"] == 1) & (detail["predicted"] == 0)]
                    fn[["message_id_new"]].rename(columns={"message_id_new": "message_id"}) \
                        .to_csv(os.path.join(args.output_dir, f"{name}_message_false_negatives.csv"),
                                index=False)

    # ---- seeds: labels transferred from the primary model
    seed_rows = []
    for name, seed_dir, ref_doc_path, label_path in args.seed_model:
        labels = load_topic_labels(label_path)
        ref_doc = pd.read_csv(ref_doc_path, usecols=["sentence_id", "Topic"])
        for path in sorted(glob.glob(os.path.join(seed_dir, "*_topics_reduced.npy"))):
            seed = int(re.search(r"_seed(\d+)_", path).group(1))
            seed_topics = np.load(path)
            seed_labels = transfer_labels(seed_topics, ref_doc["Topic"].to_numpy(), labels)
            tmp = ref_doc.assign(Topic=seed_topics)
            tmp_path = os.path.join(args.output_dir, f".tmp_{name}_seed{seed}.csv")
            tmp.to_csv(tmp_path, index=False)
            topic_of_sentence = full_topic_series(tmp_path, sentences)
            os.remove(tmp_path)
            msg_of_sentence = message_of_sentence(sentences, ref_doc_path).reindex(topic_of_sentence.index)
            row = {"model": name, "seed": seed, "n_topics": len(set(seed_topics) - {-1})}
            if ref is not None:
                r, detail = eval_sentence_level(name, topic_of_sentence, seed_labels, ref, None, args, None)
                row.update({f"sentence_{k}": r[k] for k in ["sensitivity", "specificity", "ppv", "npv",
                                                            "f1", "accuracy", "kappa"]})
            if mref is not None:
                pred = message_predictions(topic_of_sentence, msg_of_sentence, seed_labels, args)
                r, _ = eval_message_level(name, pred, mref, args, None)
                row.update({f"message_{k}": r[k] for k in ["sensitivity", "specificity", "ppv", "npv",
                                                           "f1", "accuracy", "kappa"]})
            pred_all = message_predictions(topic_of_sentence, msg_of_sentence, seed_labels, args)
            row["pct_messages_exclusively_non_clinical"] = float(100 * (pred_all == 0).mean())
            seed_rows.append(row)

    # ---- save
    order = ["model", "level", "scenario", "n", "TP", "FP", "FN", "TN", "sensitivity", "specificity",
             "ppv", "npv", "f1", "accuracy", "kappa"]
    for rows, fname in [(results, "validation_metrics.csv"),
                        (scenario_rows, "validation_metrics_scenarios.csv")]:
        if rows:
            df = pd.DataFrame(rows)
            df = df[[c for c in order if c in df.columns] + [c for c in df.columns if c not in order]]
            df.to_csv(os.path.join(args.output_dir, fname), index=False)
    if results:
        pd.set_option("display.width", 220)
        show = pd.DataFrame(results)[[c for c in order if c in pd.DataFrame(results).columns]]
        print("\n" + show.round(3).to_string(index=False))
    if seed_rows:
        seeds = pd.DataFrame(seed_rows)
        seeds.to_csv(os.path.join(args.output_dir, "validation_metrics_per_seed.csv"), index=False)
        summary = seeds.drop(columns="seed").groupby("model").agg(["mean", "std", "min", "max"])
        summary.to_csv(os.path.join(args.output_dir, "validation_metrics_across_seeds.csv"))
        print("\nAcross seeds:\n", summary.round(3).T.to_string())
    print(f"\nSaved to {args.output_dir}")


if __name__ == "__main__":
    main()
