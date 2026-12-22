#!/usr/bin/env python
"""Check that nothing that would be committed contains patient data.

Run from the repository root before every commit (or install it as a pre-commit hook,
see README):

    python scripts/check_no_patient_data.py

It checks every file that `git add -A` would commit (tracked files, plus untracked
files that are not ignored) for:
  - forbidden locations and file types (data/, embeddings/, *.npy, *document_info*, ...)
  - columns that hold text in CSV/Excel files (sentence, message, text, Representative_Docs, ...)
  - cells and JSON strings that look like Dutch sentences rather than topic words or labels
  - notebooks with saved outputs (clear them first: Kernel > Restart & Clear Output)
  - files larger than 50 MB

Exit code 1 if anything is found. The text check is a heuristic: it catches sentences,
it does not prove their absence. Look at what you commit.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

FORBIDDEN_PATH = re.compile(
    r"(^|/)(data|embeddings|chunks|logs|slurm)/|\.(npy|npz|pkl|parquet|feather|pt|log)$"
    r"|document_info|predictions|false_negative|unmatched|message_level_topics|message_id_map|_tokens"
    r"|representative", re.I)
TEXT_COLUMNS = {
    "sentence", "sentences", "sentence_en", "sentence_nl", "message", "messages", "message_en",
    "message_nl", "text", "texts", "document", "documents", "doc", "docs", "content", "body",
    "representative_docs", "representative_docs_en", "original_text", "clean_text", "raw_text",
    "bericht", "zin",
}
DUTCH_FUNCTION_WORDS = set(
    "ik mijn me mij je jij u uw we wij ons onze de het een en dat die is ben bent heb hebt heeft "
    "niet met voor op van in aan maar wil kan zou graag nog al ook er hier dit".split())
MAX_MB = 50


def files_to_commit():
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                         capture_output=True, text=True, check=True).stdout
    return sorted(f for f in out.split("\0") if f and Path(f).is_file())


def looks_like_sentence(s):
    """True for running Dutch text; False for word lists, labels and numbers."""
    s = str(s).strip()
    words = re.findall(r"[a-zA-ZÀ-ÿ']+", s.lower())
    if len(words) < 6:
        return False
    parts = [p.strip(" '\"[]") for p in re.split(r"[,;|]", s)]
    if len(parts) >= 4 and all(len(p.split()) <= 3 for p in parts):
        return False                                   # list of top words / topic ids
    share = sum(w in DUTCH_FUNCTION_WORDS for w in words) / len(words)
    return share >= 0.25


def check_table(df, where):
    problems = []
    for col in df.columns:
        if str(col).strip().lower() in TEXT_COLUMNS and df[col].dtype == object:
            problems.append(f"{where}: text column '{col}'")
    for col in df.select_dtypes(include="object").columns:
        hits = [v for v in df[col].dropna().astype(str) if looks_like_sentence(v)]
        if hits:
            problems.append(f"{where}: column '{col}' has {len(hits)} sentence-like cell(s), "
                            f"e.g. '{hits[0][:60]}...'")
    return problems


def json_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from json_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from json_strings(v)


def check_file(f):
    p = Path(f)
    problems = []
    if FORBIDDEN_PATH.search(f):
        return [f"{f}: forbidden location or file type"]
    if p.stat().st_size > MAX_MB * 1e6:
        problems.append(f"{f}: larger than {MAX_MB} MB")
    suffix = p.suffix.lower()
    try:
        if suffix in (".csv", ".tsv"):
            problems += check_table(pd.read_csv(p, sep="\t" if suffix == ".tsv" else ",",
                                                low_memory=False), f)
        elif suffix in (".xlsx", ".xls"):
            for sheet, df in pd.read_excel(p, sheet_name=None).items():
                problems += check_table(df, f"{f} [{sheet}]")
        elif suffix == ".ipynb":
            nb = json.loads(p.read_text(encoding="utf-8"))
            n = sum(len(c.get("outputs", [])) for c in nb.get("cells", []))
            if n:
                problems.append(f"{f}: notebook has {n} saved output(s); clear outputs first")
        elif suffix == ".json":
            hits = [s for s in json_strings(json.loads(p.read_text(encoding="utf-8")))
                    if looks_like_sentence(s)]
            if hits:
                problems.append(f"{f}: {len(hits)} sentence-like string(s), e.g. '{hits[0][:60]}...'")
    except Exception as e:  # unreadable file: flag it rather than skip it
        problems.append(f"{f}: could not be checked ({e})")
    return problems


def main():
    files = files_to_commit()
    problems = [p for f in files for p in check_file(f)]
    print(f"Checked {len(files)} files.")
    if problems:
        print("\nPROBLEMS - do not commit until these are resolved:")
        for p in problems:
            print("  " + p)
        sys.exit(1)
    print("No patient data found.")


if __name__ == "__main__":
    main()
