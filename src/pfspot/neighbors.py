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


# --------------------------------------------------------------------------- #
# The two analyses of knn_analysis.ipynb (Ark), as functions for final_analysis.ipynb.
# Logic is unchanged from the notebook.
# --------------------------------------------------------------------------- #
def overlap_summary(raw: pd.DataFrame, adjusted: pd.DataFrame, ks=(5, 10, 20)):
    """How many of each word's k nearest neighbours survive genre adjustment.

    Returns (summary table in %, per-word overlap at k = 10, raw neighbour table, adjusted neighbour table).
    """
    raw_nb, adj_nb = compare_embeddings(raw, adjusted, k=max(ks))
    by_k = {k: neighbor_overlap(raw_nb.query("rank <= @k"), adj_nb.query("rank <= @k")) for k in ks}
    summary = pd.DataFrame({
        "mean overlap (%)": {k: v.mean() * 100 for k, v in by_k.items()},
        "median overlap (%)": {k: v.median() * 100 for k, v in by_k.items()},
        "no neighbour shared (%)": {k: v.eq(0).mean() * 100 for k, v in by_k.items()},
    }).rename_axis("k")
    return summary, by_k[10 if 10 in by_k else max(ks)], raw_nb, adj_nb


def stable_mutual_pairs(result, words, k: int = 10, min_count: int = 30, seed: int = 42):
    """Mutual k-NN pairs in the genre-adjusted profiles that are also mutual in BOTH halves of an
    artist-grouped split (each half refits standardisation, genre adjustment and profiles).

    Returns (stable pairs table, number of mutual pairs in the full data, split sizes).
    """
    from sklearn.model_selection import GroupShuffleSplit

    from . import data, embedding, preprocess

    artist = result.df["artist"].map(data.normalize_key)
    left, right = next(GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed).split(result.df, groups=artist))
    term, vocab = result.dtm.D, result.dtm.vocab
    counts = [np.asarray(term[r].sum(axis=0)).ravel() for r in (left, right)]
    eligible = np.isin(vocab, list(words)) & (counts[0] >= min_count) & (counts[1] >= min_count)
    split_words = vocab[eligible]
    halves = []
    for rows in (left, right):
        albums = result.df.iloc[rows]
        resid = preprocess.residualize(preprocess.standardize(albums), data.genre_dummies(albums["genres"]))
        halves.append(embedding.word_feature_embedding(term[rows][:, eligible], resid, split_words).z)
    h_left, h_right = compare_embeddings(*halves, k=k)
    split_words = h_left["word"].unique()
    full = mutual_neighbors(cosine_neighbors(result.emb_resid.z.loc[split_words], k=k))
    stable = full.copy()
    for t in (h_left, h_right):
        stable = stable.merge(mutual_neighbors(t)[["word", "neighbor"]], on=["word", "neighbor"])
    return stable, len(full) // 2, (len(left), len(right))
