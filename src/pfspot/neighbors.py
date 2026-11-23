"""Cosine neighborhoods for any DataFrame indexed by word."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.neighbors import NearestNeighbors


def _usable_vectors(embedding: pd.DataFrame) -> pd.DataFrame:
    if not embedding.index.is_unique or embedding.index.hasnans:
        raise ValueError("Use one row per word with a unique, nonmissing index.")
    vectors = embedding.to_numpy(dtype=float)
    valid = np.isfinite(vectors).all(axis=1) & np.any(vectors != 0, axis=1)
    return embedding.loc[valid].sort_index()


def _cosine_neighbors(embedding: pd.DataFrame, k: int) -> pd.DataFrame:
    if k < 1:
        raise ValueError("k must be positive.")
    if len(embedding) < 2:
        raise ValueError("At least two usable words are required.")

    k = min(k, len(embedding) - 1)
    words = embedding.index.to_numpy()
    vectors = embedding.to_numpy(dtype=float)
    # Rescale each row before cosine to handle very small or very large vectors.
    vectors = vectors / np.abs(vectors).max(axis=1, keepdims=True)
    model = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute")
    with config_context(working_memory=64):
        # Omitting query rows searches the fitted data and excludes each word itself.
        distances, indices = model.fit(vectors).kneighbors()

    return pd.DataFrame({
        "word": np.repeat(words, k),
        "neighbor": words[indices.ravel()],
        "rank": np.tile(np.arange(1, k + 1), len(words)),
        "similarity": 1 - distances.ravel(),
    })


def cosine_neighbors(embedding: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """Return ranked neighbors, dropping rows with zero or nonfinite vectors."""
    return _cosine_neighbors(_usable_vectors(embedding), k)


def compare_embeddings(
    first: pd.DataFrame, second: pd.DataFrame, k: int = 10
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return two ranked neighbor tables using the same usable vocabulary.

    Embeddings can have different dimensions. Compare ranks or memberships
    across spaces because cosine scores can have different distributions.
    """
    first, second = _usable_vectors(first), _usable_vectors(second)
    words = first.index.intersection(second.index)
    return _cosine_neighbors(first.loc[words], k), _cosine_neighbors(second.loc[words], k)


def neighbor_overlap(first: pd.DataFrame, second: pd.DataFrame) -> pd.Series:
    """Fraction of neighbors shared per word for equally sized lists on one vocabulary."""
    left_size = first.groupby("word").size()
    right_size = second.groupby("word").size()
    if not left_size.equals(right_size):
        raise ValueError("Compare the same words with the same number of neighbors.")
    shared = first[["word", "neighbor"]].merge(second[["word", "neighbor"]])
    counts = shared.groupby("word").size().reindex(left_size.index, fill_value=0)
    return (counts / left_size).rename("overlap")


def mutual_neighbors(neighbors: pd.DataFrame) -> pd.DataFrame:
    """Keep links where both words rank each other, with a row in each direction."""
    reverse = neighbors[["word", "neighbor"]].rename(
        columns={"word": "neighbor", "neighbor": "word"}
    )
    return neighbors.merge(reverse, on=["word", "neighbor"])
