"""
Translate Dutch text to English with Helsinki-NLP/opus-mt-nl-en (runs locally).

Used for (1) the example messages in Table 2 (translations reviewed by JZ and RF)
and (2) the top words of the topics (labeling sheets).

  python scripts/topic_modeling/translate.py --input data/annotations_for_assessment.csv \
      --column sentence --output data/annotations_for_assessment_en.csv
  # top words, one word per row:
  python scripts/topic_modeling/translate.py --input results/labeling/robbert_topics_for_labeling.csv \
      --column Representation --words --output results/labeling/robbert_topics_for_labeling_en.csv
"""
import argparse
from ast import literal_eval
from pathlib import Path
from typing import List

import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


MODEL_NAME = "Helsinki-NLP/opus-mt-nl-en"


BATCH_SIZE = 32
MAX_INPUT_TOKENS = 512


def choose_device() -> torch.device:
    """Select CUDA, Apple Silicon MPS, or CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")

    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return torch.device("mps")

    return torch.device("cpu")


def translate_batch(
    texts: List[str],
    tokenizer,
    model,
    device: torch.device,
) -> List[str]:
    """Translate a batch of Dutch strings into English."""
    encoded = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_INPUT_TOKENS,
    )

    encoded = {
        key: value.to(device)
        for key, value in encoded.items()
    }

    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=256,
            num_beams=4,
            early_stopping=True,
        )

    return tokenizer.batch_decode(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )


def translate_column(series: pd.Series) -> pd.Series:
    """Translate non-empty values while preserving missing rows."""
    device = choose_device()
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()

    values = series.fillna("").astype(str).tolist()
    translations = [""] * len(values)

    nonempty_indices = [
        index
        for index, text in enumerate(values)
        if text.strip()
    ]

    for start in tqdm(
        range(0, len(nonempty_indices), BATCH_SIZE),
        desc="Translating",
    ):
        batch_indices = nonempty_indices[start : start + BATCH_SIZE]
        batch_texts = [values[index] for index in batch_indices]

        batch_translations = translate_batch(
            batch_texts,
            tokenizer,
            model,
            device,
        )

        for index, translation in zip(
            batch_indices,
            batch_translations,
        ):
            translations[index] = translation

    return pd.Series(translations, index=series.index)


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate a Dutch text column to English.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--column", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target-column", default=None, help="Default: <column>_en")
    parser.add_argument("--words", action="store_true",
                        help="The column holds a list of words (e.g. BERTopic Representation); "
                             "each word is translated separately.")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"File not found: {args.input}")
    read = pd.read_excel if args.input.suffix.lower().startswith(".xls") else pd.read_csv
    dataframe = read(args.input)
    if args.column not in dataframe.columns:
        raise KeyError(f"Column {args.column!r} not found. Available columns: {list(dataframe.columns)}")
    target = args.target_column or f"{args.column}_en"

    if args.words:
        word_lists = dataframe[args.column].map(
            lambda v: literal_eval(v) if isinstance(v, str) and v.strip().startswith("[") else
            [w.strip() for w in str(v).split(",")])
        vocabulary = pd.Series(sorted({w for ws in word_lists for w in ws}))
        translated = dict(zip(vocabulary, translate_column(vocabulary)))
        dataframe[target] = word_lists.map(lambda ws: ", ".join(translated.get(w, w) for w in ws))
    else:
        dataframe[target] = translate_column(dataframe[args.column])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(args.output, index=False, encoding="utf-8")
    print(f"Saved translated CSV to: {args.output}")


if __name__ == "__main__":
    main()
