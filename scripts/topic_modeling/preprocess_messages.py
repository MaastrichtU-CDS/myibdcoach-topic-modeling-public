"""
Preprocess (anonymized) patient-provider messages for topic modeling:
cleaning, indexing and splitting patient messages into sentences.

Input: de-identified messages with the columns provider_name, user_guid, date_time,
direction and message_anonymized (or message). De-identification is done beforehand and is
not part of this script; an existing message_id column is kept.

Steps: clean -> index (if no message_id) -> select patient messages
       -> split into sentences -> mark duplicates
"""

import argparse
import os
import re

import nltk
import pandas as pd
from bs4 import BeautifulSoup
from nltk.tokenize import sent_tokenize
REQUIRED_COLUMNS = {"provider_name", "user_guid", "date_time", "direction"}

PROVIDER_CODES = {
    "mumc": "mumc",        # Maastricht University Medical Center
    "zuyderland": "zmc",   # Zuyderland Medical Center
    "antonius": "saz",     # St. Antonius Hospital
}
DIRECTION_CODES = {
    "from client": "pt",   # message from patient
    "to client": "hcp",    # message from healthcare professional
}

# --- Message cleaning ------------------------------------------------------
EMOTICONS = re.compile(r":\)|:\(|;\)")
LEADING_PUNCT = re.compile(r"^[^\w(\[]+")
ENTITIES = re.compile(
    r"\[(persoon|locatie|url|telefoonnummer|emailadres|datum|zorginstelling)\]",
    re.IGNORECASE,
)
GREETING = re.compile(
    r"^\s*(beste|geachte|dear|halloo?|hoii?|hoi hoi|goedemorgen|goede morgen|goedemiddag"
    r"|goede?n middag|goede?n avond|goedenavond|dag|helloo?|hii?|morning|good morning"
    r"|good afternoon|good evening)\s*[,!?.]*\s*",
    re.IGNORECASE,
)
SIGNOFF = re.compile(
    r"\s*\b(best regards|regards|groe?t|groe?ten|gr|groetjes?|grtjs?|mvg"
    r"|m?e?t?\s*vriendelijke?\s*gr\w*|met\s*vriendelijke?|hartelijke\s*gr\w*)\b\s*[,!?.]*\s*$",
    re.IGNORECASE,
)

# --- Sentence splitting ----------------------------------------------------
MAX_SENTENCE_LENGTH = 400   # longer sentences are split at the patterns below
MIN_SENTENCE_LENGTH = 15    # sentences of this length or shorter are dropped
KEEP_LONG = ("voedinginformatie",)  # long sentences containing these are never split

# NLTK incorrectly splits after these abbreviations; such a sentence is merged
# with the next sentence of the same message.
ABBREVIATION_END = re.compile(
    r"(\b[a-z]\.[a-z]\.[a-z]\."        # e.g. i.v.m., z.s.m.
    r"|\be\.d\."                       # e.d.
    r"|\b(?:bijv|evt|incl)\.)\s*$",    # bijv., evt., incl.
    re.IGNORECASE,
)

# Split points for long sentences; the pattern with the most matches is used.
LONG_SPLIT_PATTERNS = (
    re.compile(r"(?<!^)\b(?=(?:Maar|En|Ik|Ze|Het)\b)"),  # before these words
    re.compile(r"(?<=\.)\s*(?=[A-Z][a-z]+)"),            # after a period + capitalized word
)
LEADING_SENTENCE_PUNCT = re.compile(r"^[,!.?\]]*\s*")


# ---------------------------------------------------------------------------
# Cleaning and indexing
# ---------------------------------------------------------------------------

def clean_text(text, remove_placeholders=False):
    """Remove HTML, emoticons, leading punctuation, greetings and sign-offs.
    Optionally remove placeholders of anonymized entities (e.g. [persoon])."""
    if pd.isna(text):
        return text
    text = BeautifulSoup(text, "html.parser").get_text()
    text = LEADING_PUNCT.sub("", EMOTICONS.sub("", text))
    if remove_placeholders:
        text = ENTITIES.sub("", text)
    text = SIGNOFF.sub("", GREETING.sub("", text))
    return text.strip()


def _code(value, codes):
    value = str(value).strip().lower()
    return next((code for key, code in codes.items() if key in value), "unknown")


def index_messages(df):
    """Add a reproducible message_id like 'mumc_pt_12', numbered separately
    per provider and per direction, while keeping the input row order."""
    ordered = df.sort_values(["provider_name", "date_time", "user_guid"], kind="stable")
    prefix = (ordered["provider_name"].map(lambda v: _code(v, PROVIDER_CODES)) + "_"
              + ordered["direction"].map(lambda v: _code(v, DIRECTION_CODES)))

    unknown = prefix.str.contains("unknown")
    if unknown.any():
        print(f"Warning: {unknown.sum()} rows with unrecognized provider or direction")

    df = df.copy()
    df["message_id"] = prefix + "_" + (ordered.groupby(prefix).cumcount() + 1).astype(str)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

def _merge_abbreviation_splits(sentences):
    """Re-join sentences that NLTK split after an abbreviation (within one message)."""
    merged = []
    for sentence in sentences:
        if merged and ABBREVIATION_END.search(merged[-1]):
            merged[-1] += " " + sentence
        else:
            merged.append(sentence)
    return merged


def _split_long_sentence(sentence):
    """Split sentences longer than MAX_SENTENCE_LENGTH; keep them whole if no split point."""
    if (len(sentence) <= MAX_SENTENCE_LENGTH
            or any(keep in sentence.lower() for keep in KEEP_LONG)):
        return [sentence]
    matches = max((list(p.finditer(sentence)) for p in LONG_SPLIT_PATTERNS), key=len)
    cuts = [0] + [m.start() for m in matches] + [len(sentence)]
    return [sentence[start:end] for start, end in zip(cuts, cuts[1:])]


def split_into_sentences(text, return_dropped=False):
    """NLTK tokenization -> merge abbreviation splits -> split long sentences
    -> strip leading punctuation -> drop very short sentences
    (<= MIN_SENTENCE_LENGTH characters; with return_dropped=True also return
    how many were dropped, for the flow diagram)."""
    sentences = _merge_abbreviation_splits([s.strip() for s in sent_tokenize(text)])
    parts = (part for s in sentences for part in _split_long_sentence(s))
    cleaned = [LEADING_SENTENCE_PUNCT.sub("", part).strip() for part in parts]
    kept = [s for s in cleaned if len(s) > MIN_SENTENCE_LENGTH]
    if return_dropped:
        return kept, len(cleaned) - len(kept)
    return kept


def create_sentence_data(messages, column="message_cleaned"):
    """One row per sentence, with message_id, sentence_id and an is_duplicate flag."""
    rows, n_dropped = [], 0
    for message_id, text in zip(messages["message_id"], messages[column]):
        kept, dropped = split_into_sentences(text, return_dropped=True)
        n_dropped += dropped
        rows.extend({"message_id": message_id, "sentence": sentence} for sentence in kept)
    sentences = pd.DataFrame(rows, columns=["message_id", "sentence"])
    n_messages = sentences["message_id"].nunique()
    print(f"Sentences after splitting: {len(sentences) + n_dropped:,}; "
          f"too short (<= {MIN_SENTENCE_LENGTH} characters) and dropped: {n_dropped:,}; "
          f"kept: {len(sentences):,} from {n_messages:,} messages "
          f"({len(messages) - n_messages:,} messages had no sentence left)")
    sentences["sentence_id"] = [f"sent_{i}" for i in range(1, len(sentences) + 1)]
    sentences["is_duplicate"] = sentences.duplicated(subset="sentence", keep="first")
    return sentences


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def save_with_time_range(df, name, first_date, last_date, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"{name}_{first_date:%Y%m%d}_{last_date:%Y%m%d}.csv")
    df.to_csv(path, index=False)
    print(f"Saved {len(df):,} rows to {path}")


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def preprocess(data, needs_anonymization=False, output_dir="./data/clustering",
               save_outputs=True):
    """
    Run the complete preprocessing pipeline.

    Returns
    -------
    messages : all cleaned and indexed messages
    patient_messages : cleaned messages sent by patients
    sentences : patient messages split into sentences, with an is_duplicate flag
    """
    # 1. Standardize columns (skipped if already standardized)
    if not REQUIRED_COLUMNS.issubset(data.columns):
        print("Data is missing required columns.")
        raise ValueError("Data is missing required columns. Anonymize/Standardize the data first.")
    data = data.copy()
    data["date_time"] = pd.to_datetime(data["date_time"], format="ISO8601")

    # 2. Anonymize (optional)
    if needs_anonymization:
        print("Anonymize messages first before proceeding.")
        raise ValueError("Anonymization is required but not performed.")

    text_col = "message_anonymized" if "message_anonymized" in data.columns else "message"

    # 3. Clean (skipped if already cleaned)
    if "message_cleaned" not in data.columns:
        data["message_cleaned"] = data[text_col].map(clean_text)
        n_before = len(data)
        data = data[data["message_cleaned"].fillna("").str.strip().ne("")]
        print(f"Cleaned '{text_col}': dropped {n_before - len(data)} empty messages, "
              f"{len(data):,} remain.")

    # 4. Index (skipped if already indexed)
    if "message_id" not in data.columns:
        data = index_messages(data)

    # 5. Select patient messages
    is_patient = data["direction"].str.strip().str.lower() == "from client"
    patient_messages = data[is_patient]
    print(f"Messages from patients: {len(patient_messages):,}")

    # 6. Split into sentences and mark duplicates
    nltk.download("punkt_tab", quiet=True)
    sentences = create_sentence_data(patient_messages)
    print(f"Sentences: {len(sentences):,} "
          f"({(~sentences['is_duplicate']).sum():,} unique)")
          
    # 7. Save
    if save_outputs:
        os.makedirs(output_dir, exist_ok=True)
        outputs = {
            "sentences_for_topic_modeling": sentences,
            "cleaned_patient_messages_for_topic_modeling": patient_messages
        }
        for name, df in outputs.items():
            path = os.path.join(output_dir, f"{name}.csv")
            df.to_csv(path, index=False)
            print(f"Saved {len(df):,} rows to {path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, required=True,
                        help="Path to the dataset (.csv or .xlsx) containing the messages")
    parser.add_argument("--output_dir", type=str, default="./data/clustering",
                        help="Directory to save the processed data")
    parser.add_argument("--needs_anonymization", action="store_true",
                        help="Anonymize the 'message' column before cleaning")
    return parser.parse_args()


def main():
    args = parse_args()
    read = pd.read_csv if args.input_path.endswith(".csv") else pd.read_excel
    data = read(args.input_path)
    print(f"Dataset {args.input_path} loaded: {len(data):,} rows.")

    preprocess(data, needs_anonymization=args.needs_anonymization,
               output_dir=args.output_dir)


if __name__ == "__main__":
    main()
