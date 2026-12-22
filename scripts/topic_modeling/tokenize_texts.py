#!/usr/bin/env python3
"""
Tokenize the sentences used for topic modeling, with the same tokenizer settings
as the BERTopic CountVectorizer, as the reference corpus for topic coherence.

If the input has an 'is_duplicate' column, duplicates are dropped, so the tokens
cover the same unique sentences that were embedded and used for topic modeling.
"""

import argparse
import pickle
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

# Must match the CountVectorizer of the topic model
TOKEN_PATTERN = r"\b[a-zA-Z]{3,}\b"
NGRAM_RANGE = (1, 1)

# Placeholders of anonymized entities, e.g. [persoon], [PERSOON], [telefoon_nummer]
PLACEHOLDER = re.compile(r"\[[a-z]+(?:_[a-z]+)*\]", re.IGNORECASE)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tokenize sentences using the same tokenizer settings as the BERTopic CountVectorizer."
    )
    parser.add_argument(
        "--input-data", type=str, required=True,
        help="Excel or CSV file containing the sentences used for topic modeling."
    )
    parser.add_argument(
        "--text-column", type=str, default="sentence",
        help="Column containing the sentences (default: 'sentence')."
    )
    parser.add_argument(
        "--input-stopwords", type=str, default="config/stopwords-nl-extended.txt",
        help="Text file with one stopword per line."
    )
    parser.add_argument(
        "--output-tokens", type=str, default=None,
        help="Output pickle file (default: input path with '_tokens.pkl' appended)."
    )
    return parser.parse_args()


def read_table(path: str) -> pd.DataFrame:
    if path.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    if path.endswith(".csv"):
        return pd.read_csv(path)
    raise ValueError("Input file must be .xlsx, .xls, or .csv")


def remove_placeholders(text: str) -> str:
    return PLACEHOLDER.sub(" ", text)


def main():
    args = parse_args()

    if args.output_tokens is None:
        input_path = Path(args.input_data)
        args.output_tokens = str(input_path.with_name(f"{input_path.stem}_tokens.pkl"))
    Path(args.output_tokens).parent.mkdir(parents=True, exist_ok=True)

    df = read_table(args.input_data)
    if args.text_column not in df.columns:
        raise ValueError(f"Column '{args.text_column}' not found in input data.")

    if "is_duplicate" in df.columns:
        df = df[~df["is_duplicate"].astype(bool)]
        print(f"Duplicates removed. Unique sentences: {len(df):,}")

    with open(args.input_stopwords, "r", encoding="utf-8") as f:
        stopwords = [line.strip().lower() for line in f if line.strip()]

    analyzer = CountVectorizer(
        stop_words=stopwords,
        ngram_range=NGRAM_RANGE,
        token_pattern=TOKEN_PATTERN,
    ).build_analyzer()

    texts = df[args.text_column].fillna("").astype(str).tolist()
    n_placeholders = sum(len(PLACEHOLDER.findall(t)) for t in texts)
    tokenized = [analyzer(remove_placeholders(t)) for t in texts]

    # Texts without any tokens add no co-occurrences, so they are left out
    non_empty = [tokens for tokens in tokenized if tokens]

    with open(args.output_tokens, "wb") as f:
        pickle.dump(non_empty, f)

    print(f"Removed {n_placeholders:,} placeholders.")
    print(f"Tokenized {len(texts):,} texts, {len(texts) - len(non_empty):,} without tokens left out.")
    print(f"Saved {len(non_empty):,} tokenized texts to {args.output_tokens}")


if __name__ == "__main__":
    main()
