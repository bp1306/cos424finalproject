"""Review text -> binary word-presence matrix."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

#: Tokens: lower-case alphabetic words of length >= 3 (hyphenated words allowed,
#: e.g. "lo-fi", "hip-hop"). Numbers and punctuation are dropped.
TOKEN_PATTERN = r"(?u)\b[a-z][a-z\-]*[a-z]\b"


@dataclass
class DocTermMatrix:
    """Binary document-term matrix D (n_docs x n_words): D[i, w] = 1 iff word w appears in review i."""

    D: sparse.csr_matrix
    vocab: np.ndarray

    @property
    def doc_freq(self) -> pd.Series:
        return pd.Series(np.asarray(self.D.sum(0)).ravel(), index=self.vocab, name="doc_freq")

    def subset(self, keep) -> "DocTermMatrix":
        """Keep only the words where boolean mask ``keep`` (aligned with ``vocab``) is True."""
        keep = np.asarray(keep, bool)
        return DocTermMatrix(D=self.D[:, keep], vocab=self.vocab[keep])

    def column(self, word: str) -> np.ndarray:
        j = int(np.searchsorted(self.vocab, word))
        if j >= len(self.vocab) or self.vocab[j] != word:
            raise KeyError(word)
        return self.D[:, j].toarray().ravel().astype(bool)


def build_doc_term(
    texts: pd.Series,
    min_df: int = 100,
    max_df: float = 0.5,
    extra_stop_words: tuple[str, ...] = (),
) -> DocTermMatrix:
    """Build the binary presence matrix used to split albums by "word appears / does not".

    Parameters
    ----------
    min_df
        A word must appear in at least this many reviews. This keeps the
        "appears" group big enough for E[X | w] to be estimated reliably.
    max_df
        Drop words appearing in more than this share of reviews (near-
        universal words leave too few albums in the "does not appear" group).
    """
    stop = sorted(ENGLISH_STOP_WORDS.union(extra_stop_words))
    vec = CountVectorizer(
        lowercase=True,
        token_pattern=TOKEN_PATTERN,
        stop_words=stop,
        binary=True,
        min_df=min_df,
        max_df=max_df,
        dtype=np.int8,
    )
    D = vec.fit_transform(texts.fillna(""))
    vocab = vec.get_feature_names_out()
    order = np.argsort(vocab)  # sorted so `column()` can binary-search
    return DocTermMatrix(D=D[:, order].tocsr(), vocab=vocab[order])


def capitalization_ratio(texts: pd.Series, vocab, min_df: int = 20) -> pd.Series:
    """Share of a word's occurrences that start with a capital letter.

    Words written capitalised almost every time are proper nouns (artist,
    album, label and place names: "Sufjan", "Mogwai", "Kompakt"). Those words
    mostly encode *which artist / genre* a review is about rather than how the
    reviewer *describes* the sound, so the notebook optionally filters them.
    Sentence-initial capitals add some noise, hence a high threshold (~0.8).
    """
    vec = CountVectorizer(lowercase=False, token_pattern=r"(?u)\b[A-Za-z][A-Za-z\-]*[A-Za-z]\b", min_df=min_df)
    C = vec.fit_transform(texts.fillna(""))
    forms = vec.get_feature_names_out()
    counts = np.asarray(C.sum(0)).ravel()
    df = pd.DataFrame({"form": forms, "n": counts})
    df["word"] = df["form"].str.lower()
    df["cap"] = df["form"].str[0].str.isupper() * df["n"]
    agg = df.groupby("word")[["cap", "n"]].sum()
    ratio = (agg["cap"] / agg["n"]).reindex(vocab).fillna(0.0)
    ratio.name = "cap_ratio"
    return ratio
