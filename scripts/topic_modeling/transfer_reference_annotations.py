#!/usr/bin/env python3
"""
Transfer the sentence annotations of the OLD reference set to the sentences of the NEW split.

Run where the sentence text is. By default the outputs contain ids, scores and labels only;
--include-text adds a review file with both texts (keep it in the secure environment).

Inputs
  --old-reference   old reference set: message_id, sentence_id, sentence, Final_Annotations
                    (old ids)
  --new-sentences   ALL sentences used for topic modeling: message_id, sentence_id, sentence,
                    is_duplicate (new ids; duplicates included, so a repeated line such as
                    "[APOTHEEK] [LOCATIE]" is still found in its own message)
  --message-map     data/annotations/reference_messages_old_to_current.csv
                    (old_message_id -> current_message_id (msg_N) / current_message_id_alt
                    (mumc_pt_N); the column that matches the new message ids is used)

Matching, within the mapped message only. Texts are normalised first: lower case, punctuation
removed, placeholders unified ([LOCATIE-1] -> [LOCATIE], [PERSON] -> [PERSOON]). Per old
sentence the best new sentence is chosen and typed:
  exact      identical normalised text
  same_start identical first --start-chars characters (default 20) and ratio >= --min-start-ratio
  fuzzy      fuzz.ratio >= --min-ratio (default 85)
  contained  one text lies inside the other (fuzz.partial_ratio >= --min-partial, default 95,
             and the shorter text has at least 10 characters): a split or merged sentence
  unmatched  otherwise
Then, for old sentences that were split in the new data, further new pieces that lie inside the
old sentence (partial_ratio >= --min-partial) get the annotation too (`split_piece`).

Outputs (--output-dir)
  old_to_new_sentence_map.csv   one row per old sentence: ids, match type, scores, annotation
  new_reference_set.csv         one row per annotated NEW sentence: message_id, sentence_id,
                                is_duplicate, Final_Annotations, n_old_sentences, match_types,
                                conflict (old sentences merged into one new sentence with
                                different labels -> Final_Annotations left empty)
  transfer_summary.csv          counts per match type and per message status
  review_with_text.csv          only with --include-text: old and new text side by side

Usage
  python scripts/topic_modeling/transfer_reference_annotations.py \
    --old-reference data/annotations/sentence_annotations_final.csv \
    --new-sentences data/clustering/sentences_for_topic_modeling.csv \
    --message-map data/annotations/reference_messages_old_to_current.csv \
    --output-dir results/validation --include-text
"""
import argparse
import os
import re

import pandas as pd

try:
    from rapidfuzz import fuzz
except ImportError:  # pragma: no cover
    from difflib import SequenceMatcher

    class fuzz:  # minimal fallback with the same 0-100 scale
        @staticmethod
        def ratio(a, b):
            return 100 * SequenceMatcher(None, a, b).ratio()

        @staticmethod
        def partial_ratio(a, b):
            short, long_ = sorted((a, b), key=len)
            if not short:
                return 0.0
            m = SequenceMatcher(None, short, long_).find_longest_match(0, len(short), 0, len(long_))
            return 100 * m.size / len(short)

PLACEHOLDER = re.compile(r"\[\s*([A-Za-z_]+)(?:-\d+)?\s*\]")
SYNONYMS = {"person": "persoon", "institution": "zorginstelling"}


def normalise(text):
    if pd.isna(text):
        return ""
    def ph(m):
        tag = m.group(1).lower()
        return f" ph{SYNONYMS.get(tag, tag)} "
    s = PLACEHOLDER.sub(ph, str(text)).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def read_table(path):
    return pd.read_excel(path) if path.endswith((".xlsx", ".xls")) else pd.read_csv(path)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--old-reference", required=True)
    p.add_argument("--new-sentences", required=True)
    p.add_argument("--message-map", default="data/annotations/reference_messages_old_to_current.csv")
    p.add_argument("--label-column", default="Final_Annotations")
    p.add_argument("--start-chars", type=int, default=20)
    p.add_argument("--min-start-ratio", type=float, default=60)
    p.add_argument("--min-ratio", type=float, default=85)
    p.add_argument("--min-partial", type=float, default=95)
    p.add_argument("--output-dir", default="results/validation")
    p.add_argument("--include-text", action="store_true",
                   help="Also write review_with_text.csv (contains patient text!).")
    return p.parse_args()


def classify(o, n, args):
    """Match type and scores for one (old, new) pair of normalised texts."""
    ratio = fuzz.ratio(o, n)
    partial = fuzz.partial_ratio(o, n) if min(len(o), len(n)) >= 10 else 0.0
    if o == n:
        return "exact", 100.0, 100.0
    k = args.start_chars
    if len(o) >= k and len(n) >= k and o[:k] == n[:k] and ratio >= args.min_start_ratio:
        return "same_start", ratio, partial
    if ratio >= args.min_ratio:
        return "fuzzy", ratio, partial
    if partial >= args.min_partial:
        return "contained", ratio, partial
    return "unmatched", ratio, partial


RANK = {"exact": 4, "same_start": 3, "fuzzy": 2, "contained": 1, "unmatched": 0}


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    old = read_table(args.old_reference)
    new = read_table(args.new_sentences)
    mmap = read_table(args.message_map)
    for name, df, cols in [("old reference", old, ["message_id", "sentence_id", "sentence",
                                                   args.label_column]),
                           ("new sentences", new, ["message_id", "sentence_id", "sentence"])]:
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"{name} lacks columns {missing}")
    if "is_duplicate" not in new.columns:
        new["is_duplicate"] = False

    # which column of the message map holds the ids used in the new sentence file?
    new_ids = set(new["message_id"])
    target = max(["current_message_id", "current_message_id_alt"],
                 key=lambda c: mmap[c].isin(new_ids).sum() if c in mmap else -1)
    print(f"New message ids taken from '{target}' "
          f"({mmap[target].isin(new_ids).sum():,} of {len(mmap):,} messages found)")
    msg_new = mmap.set_index("old_message_id")[target]

    old["_norm"] = old["sentence"].map(normalise)
    new["_norm"] = new["sentence"].map(normalise)
    new["_order"] = range(len(new))
    by_msg = {m: g for m, g in new.groupby("message_id", sort=False)}

    rows, pieces = [], []
    for old_mid, g_old in old.groupby("message_id", sort=False):
        new_mid = msg_new.get(old_mid)
        g_new = by_msg.get(new_mid) if pd.notna(new_mid) else None
        for _, o in g_old.iterrows():
            row = dict(old_message_id=old_mid, old_sentence_id=o["sentence_id"],
                       new_message_id=new_mid if g_new is not None else None,
                       new_sentence_id=None, match_type="no message" if g_new is None
                       else "unmatched", ratio=None, partial_ratio=None,
                       label=o[args.label_column])
            if g_new is not None:
                best = None
                for _, n in g_new.iterrows():
                    kind, ratio, partial = classify(o["_norm"], n["_norm"], args)
                    key = (RANK[kind], ratio, partial)
                    if best is None or key > best[0]:
                        best = (key, kind, n["sentence_id"], ratio, partial)
                _, kind, sid, ratio, partial = best
                row.update(ratio=round(ratio, 1), partial_ratio=round(partial, 1))
                if kind != "unmatched":
                    row.update(new_sentence_id=sid, match_type=kind)
                # extra pieces of a split old sentence
                for _, n in g_new.iterrows():
                    if n["sentence_id"] == row["new_sentence_id"] or len(n["_norm"]) < 10:
                        continue
                    if len(n["_norm"]) < len(o["_norm"]) and \
                            fuzz.partial_ratio(n["_norm"], o["_norm"]) >= args.min_partial:
                        pieces.append(dict(old_message_id=old_mid, old_sentence_id=o["sentence_id"],
                                           new_message_id=new_mid, new_sentence_id=n["sentence_id"],
                                           match_type="split_piece",
                                           ratio=round(fuzz.ratio(o["_norm"], n["_norm"]), 1),
                                           partial_ratio=100.0, label=o[args.label_column]))
            rows.append(row)

    xmap = pd.DataFrame(rows)
    allmap = pd.concat([xmap, pd.DataFrame(pieces, columns=xmap.columns)], ignore_index=True) \
        if pieces else xmap.copy()
    xmap.rename(columns={"label": args.label_column}).to_csv(
        os.path.join(args.output_dir, "old_to_new_sentence_map.csv"), index=False)

    # new reference set: one row per annotated new sentence
    hit = allmap.dropna(subset=["new_sentence_id"])
    agg = hit.groupby("new_sentence_id").agg(
        labels=("label", lambda x: sorted(set(x))),
        n_old_sentences=("old_sentence_id", "nunique"),
        old_sentence_ids=("old_sentence_id", lambda x: ";".join(x)),
        match_types=("match_type", lambda x: ";".join(sorted(set(x)))),
    )
    agg["conflict"] = agg["labels"].map(len) > 1
    agg[args.label_column] = agg["labels"].map(lambda l: l[0] if len(l) == 1 else None)
    ref_new = new.set_index("sentence_id").loc[agg.index, ["message_id", "is_duplicate", "_order"]] \
        .join(agg.drop(columns="labels")).sort_values("_order").drop(columns="_order") \
        .rename_axis("sentence_id").reset_index()
    ref_new = ref_new[["message_id", "sentence_id", "is_duplicate", args.label_column,
                       "n_old_sentences", "old_sentence_ids", "match_types", "conflict"]]
    ref_new.to_csv(os.path.join(args.output_dir, "new_reference_set.csv"), index=False)

    summary = pd.concat([
        xmap["match_type"].value_counts().rename_axis("value").reset_index()
            .assign(what="old sentences by match type"),
        pd.DataFrame({"value": ["split_piece"], "count": [len(pieces)],
                      "what": ["extra new pieces of split old sentences"]}),
        pd.DataFrame({"value": ["new reference sentences", "conflicts (label left empty)",
                                "of which is_duplicate"],
                      "count": [len(ref_new), int(ref_new["conflict"].sum()),
                                int(ref_new["is_duplicate"].sum())],
                      "what": ["new reference set"] * 3}),
    ])[["what", "value", "count"]]
    summary.to_csv(os.path.join(args.output_dir, "transfer_summary.csv"), index=False)
    print(summary.to_string(index=False))

    if args.include_text:
        t_old = old.set_index("sentence_id")["sentence"]
        t_new = new.set_index("sentence_id")["sentence"]
        rev = allmap.assign(old_sentence=allmap["old_sentence_id"].map(t_old),
                            new_sentence=allmap["new_sentence_id"].map(t_new))
        rev = rev.sort_values(["old_message_id", "old_sentence_id", "match_type"])
        path = os.path.join(args.output_dir, "review_with_text.csv")
        rev.to_csv(path, index=False)
        print(f"Review file WITH PATIENT TEXT: {path} (keep in the secure environment)")


if __name__ == "__main__":
    main()
