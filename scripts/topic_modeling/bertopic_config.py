#!/usr/bin/env python3
"""
Shared BERTopic settings and helpers for the topic-modeling pipeline.

Every script that fits or evaluates a BERTopic model (grid search, final
models, seed stability, hierarchical merging, tokenization for coherence)
imports from here, so that all analyses use identical settings.

Fixed settings (reported in Appendix A of the manuscript):
  - CountVectorizer: single words (ngram_range=(1, 1)) of >= 3 letters
    (TOKEN_PATTERN), extended Dutch stop-word list, min_df=2,
    anonymization placeholders such as [PERSOON] removed before vectorizing
  - UMAP: min_dist=0.0, metric="cosine", random_state=<seed> (default 42)
  - HDBSCAN: metric="euclidean", cluster_selection_method="eom"
  - Outlier reduction (final models only): strategy="embeddings"
"""
import re

import numpy as np
import pandas as pd

# ------------------------------------------------------------------
# Paths (relative to the repository root; run all scripts from there)
# ------------------------------------------------------------------
SENTENCES_FILE = "data/clustering/sentences_for_topic_modeling.csv"
TOKENS_FILE = "data/clustering/sentences_for_topic_modeling_tokens.pkl"
STOPWORDS_FILE = "config/stopwords-nl-extended.txt"
EMBEDDINGS_TEMPLATE = "embeddings/topic_modeling/{model_name}_sentences_for_topic_modeling.npy"
MODEL_SPECS_FILE = "results/model_comparison/top_ranked_models.csv"

DEFAULT_SEED = 42

# ------------------------------------------------------------------
# Vectorizer settings
# ------------------------------------------------------------------
TOKEN_PATTERN = r"\b[a-zA-Z]{3,}\b"
NGRAM_RANGE = (1, 1)
MIN_DF = 2

# Placeholders of anonymized entities, e.g. [persoon], [PERSOON], [telefoon_nummer]
PLACEHOLDER = re.compile(r"\[[a-z]+(?:_[a-z]+)*\]", re.IGNORECASE)

PARAMS = ["min_cluster_size", "n_components", "n_neighbors"]


def remove_placeholders(text: str) -> str:
    return PLACEHOLDER.sub(" ", text)


def load_stopwords(path=STOPWORDS_FILE):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_unique_sentences(path=SENTENCES_FILE, text_column="sentence"):
    """The unique sentences, in file order = the order of the embeddings.

    Returns (dataframe of unique sentences, list of placeholder-free docs).
    """
    read = pd.read_csv if path.lower().endswith(".csv") else pd.read_excel
    df = read(path)
    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' not found in {path}.")
    if "is_duplicate" in df.columns:
        df = df[~df["is_duplicate"].astype(bool)]
    df = df.reset_index(drop=True)
    df[text_column] = df[text_column].fillna("").astype(str)
    docs = [remove_placeholders(s) for s in df[text_column]]
    return df, docs


def make_vectorizer(stopwords):
    from sklearn.feature_extraction.text import CountVectorizer
    return CountVectorizer(stop_words=stopwords, min_df=MIN_DF, ngram_range=NGRAM_RANGE,
                           token_pattern=TOKEN_PATTERN)


def build_model(min_cluster_size, n_components, n_neighbors, stopwords,
                seed=DEFAULT_SEED, verbose=False):
    """The BERTopic configuration used in the grid search and for the final models."""
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from umap import UMAP
    return BERTopic(
        vectorizer_model=make_vectorizer(stopwords),
        umap_model=UMAP(n_neighbors=int(n_neighbors), n_components=int(n_components),
                        min_dist=0.0, metric="cosine", random_state=int(seed)),
        hdbscan_model=HDBSCAN(min_cluster_size=int(min_cluster_size), metric="euclidean",
                              cluster_selection_method="eom", prediction_data=False),
        calculate_probabilities=False,
        verbose=verbose,
    )


# ------------------------------------------------------------------
# Evaluation metrics (identical definitions everywhere)
# ------------------------------------------------------------------
def get_top_words(topic_model, top_n=10):
    """Top-n words of every non-outlier topic."""
    top_words = []
    for topic_num, word_score_list in topic_model.get_topics().items():
        if topic_num == -1:
            continue
        words = [word for word, _ in word_score_list[:top_n] if word.strip()]
        if words:
            top_words.append(words)
    return top_words


def get_coverage(topic_model):
    """Document assignment rate: share of documents not in the outlier topic (-1)."""
    topics = np.asarray(topic_model.topics_)
    return float(np.mean(topics != -1))


def get_nr_topics(topic_model):
    return len(set(topic_model.topics_) - {-1})


def get_topic_diversity(top_words, topk=10):
    """Share of unique words among the top-k words of all topics (Dieng et al., OCTIS)."""
    from topic_diversity import TopicDiversity
    return TopicDiversity(topk=topk).score({"topics": top_words})


def get_coherence(top_words, tokenized_texts, dictionary, measure="c_v", processes=-1):
    """C_v ('c_v') or NPMI ('c_npmi') coherence of the top words (gensim).

    processes=1 is needed inside joblib/multiprocessing workers, where gensim
    cannot start its own worker processes.
    """
    from gensim.models.coherencemodel import CoherenceModel
    if not top_words:
        return np.nan
    return CoherenceModel(topics=top_words, texts=tokenized_texts, dictionary=dictionary,
                          coherence=measure, processes=processes).get_coherence()


def get_c_v(top_words, tokenized_texts, dictionary, processes=-1):
    return get_coherence(top_words, tokenized_texts, dictionary, "c_v", processes)


def get_npmi(top_words, tokenized_texts, dictionary, processes=-1):
    return get_coherence(top_words, tokenized_texts, dictionary, "c_npmi", processes)


def drop_document_text(topic_info: pd.DataFrame) -> pd.DataFrame:
    """Remove columns that contain patient sentences (e.g. Representative_Docs),
    so that saved topic tables can be shared without exposing message text."""
    return topic_info.drop(columns=[c for c in topic_info.columns
                                    if c in ("Representative_Docs", "Document")], errors="ignore")
