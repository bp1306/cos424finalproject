r"""Graph-based word embeddings: connect words through musically similar albums.

Pipeline
--------
1. **Album graph** ``A`` (n x n): connect every album to its ``k`` nearest albums in
   standardised Spotify-feature space. ``A`` is symmetric and binary, with a zero
   diagonal: an album is never its own neighbour.
2. **Word graph** ``M = W^T A W`` (V x V), where ``W`` (n x V) is the album x word
   presence matrix. Entry by entry,

   .. math::  M_{uv} = \sum_{i,j} W_{iu} A_{ij} W_{jv}

   counts the pairs of *neighbouring* albums (i, j) such that word u is used in the
   review of i and word v in the review of j. Because A has a zero diagonal, two words
   are never linked merely because they appear in the *same* review; every link goes
   through a pair of different albums that sound alike.
3. **PPMI re-weighting.** Raw counts are dominated by frequent words, so each entry
   is compared with what we would expect if neighbours were chosen at random:

   .. math::  \mathrm{PMI}_{uv} = \log \frac{M_{uv}\, T}{r_u\, r_v},\qquad
              r_u = \textstyle\sum_v M_{uv},\; T = \sum_{uv} M_{uv}

   and negative values are set to zero (positive PMI). PMI > 0 means that albums
   described with u and albums described with v are musical neighbours more often
   than chance.
4. **Truncated SVD** of the PPMI matrix, keeping the top ``d`` components. Word
   vectors are :math:`U_d \Sigma_d^{1/2}`, the standard choice for SVD-based word
   embeddings (Levy, Goldberg & Dagan, 2015).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.extmath import randomized_svd


# --------------------------------------------------------------------------- #
# 1. Album graph
# --------------------------------------------------------------------------- #
def album_knn_graph(X: pd.DataFrame | np.ndarray, k: int = 10, groups=None) -> sparse.csr_matrix:
    """Symmetric k-nearest-neighbour graph between albums (Euclidean distance on standardised features).

    Each album is linked to its ``k`` nearest *other* albums; the graph is then made
    symmetric (an edge exists if either album is among the other's k nearest), so every
    album has degree >= k. If ``groups`` (e.g. artist names) is given, neighbours from
    the same group are skipped, so links only ever join *different* artists.
    """
    Xv = np.asarray(X, dtype=np.float64)
    n = len(Xv)
    codes = None if groups is None else pd.Series(groups).astype("category").cat.codes.to_numpy()
    # ask for extra candidates so that dropping self / same-artist neighbours still leaves k
    extra = 1 if codes is None else 1 + int(pd.Series(codes).value_counts().max())
    nn = NearestNeighbors(n_neighbors=min(n, k + extra)).fit(Xv)
    _, idx = nn.kneighbors(Xv)

    rows, cols = [], []
    for i in range(n):
        cand = idx[i][idx[i] != i]
        if codes is not None:
            cand = cand[codes[cand] != codes[i]]
        cand = cand[:k]
        rows.append(np.full(len(cand), i))
        cols.append(cand)
    r, c = np.concatenate(rows), np.concatenate(cols)
    A = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.float64)
    A.setdiag(0)
    A.eliminate_zeros()
    return A.tocsr()


# --------------------------------------------------------------------------- #
# 2. Word graph and 3. PPMI
# --------------------------------------------------------------------------- #
def word_graph(W: sparse.spmatrix, A: sparse.spmatrix) -> np.ndarray:
    """M = W^T A W as a dense (V x V) float32 array."""
    W = sparse.csr_matrix(W, dtype=np.float32)
    AW = (sparse.csr_matrix(A, dtype=np.float32) @ W).toarray()      # n x V: per album, how many neighbours use each word
    return np.asarray(W.T @ AW, dtype=np.float32)                     # V x V


def ppmi(M: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Positive pointwise mutual information of a symmetric co-occurrence matrix."""
    M = np.asarray(M, dtype=np.float64)
    r = M.sum(1)
    T = r.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((M * T + eps) / (np.outer(r, r) + eps))
    pmi[~np.isfinite(pmi)] = 0.0
    return np.maximum(pmi, 0.0).astype(np.float32)


def pmi_diagonal(M: np.ndarray) -> np.ndarray:
    """PMI of each word with itself: log(M_uu T / r_u^2).

    Measures how *sonically coherent* a word is: whether the albums described with it
    are musical neighbours of each other more often than chance.
    """
    M = np.asarray(M, dtype=np.float64)
    r = M.sum(1)
    T = r.sum()
    with np.errstate(divide="ignore"):
        return np.log(np.diag(M) * T / r**2)


# --------------------------------------------------------------------------- #
# 4. Truncated SVD
# --------------------------------------------------------------------------- #
@dataclass
class GraphEmbedding:
    vectors: pd.DataFrame          # V x d word vectors  U_d * S_d^power
    singular_values: np.ndarray    # top singular values of the PPMI matrix
    A: sparse.csr_matrix           # album graph
    M: np.ndarray                  # raw word graph W^T A W
    P: np.ndarray                  # PPMI matrix

    def unit(self) -> pd.DataFrame:
        """Row-normalised vectors (for cosine similarity)."""
        V = self.vectors.to_numpy()
        return pd.DataFrame(V / np.linalg.norm(V, axis=1, keepdims=True), index=self.vectors.index)


def svd_embedding(P: np.ndarray, vocab, dim: int = 50, power: float = 0.5, seed: int = 0):
    """Truncated (randomised) SVD of the PPMI matrix. Returns (vectors DataFrame, singular values)."""
    U, S, _ = randomized_svd(P, n_components=dim, n_iter=7, random_state=seed)
    vecs = U * S**power
    return pd.DataFrame(vecs, index=pd.Index(vocab, name="word"), columns=[f"d{i + 1}" for i in range(dim)]), S


def build(W, X, vocab, k: int = 10, dim: int = 50, groups=None, seed: int = 0) -> GraphEmbedding:
    """Run steps 1-4 end to end."""
    A = album_knn_graph(X, k=k, groups=groups)
    M = word_graph(W, A)
    P = ppmi(M)
    vecs, S = svd_embedding(P, vocab, dim=dim, seed=seed)
    return GraphEmbedding(vecs, S, A, M, P)


# --------------------------------------------------------------------------- #
# Using and checking the embedding
# --------------------------------------------------------------------------- #
def nearest(unit: pd.DataFrame, word: str, k: int = 10) -> pd.Series:
    """Cosine nearest neighbours of ``word`` (``unit`` must be row-normalised)."""
    sims = pd.Series(unit.to_numpy() @ unit.loc[word].to_numpy(), index=unit.index).drop(word)
    return sims.nlargest(k)


def similarity_agreement(E1: pd.DataFrame, E2: pd.DataFrame, words) -> float:
    """Correlation between the word-word cosine-similarity matrices of two embeddings.

    Rotation-invariant, so it compares embeddings that were fitted separately (e.g. on two
    halves of the data, or with different settings) without having to align their axes.
    """
    def sims(E):
        U = E.loc[words].to_numpy()
        U = U / np.linalg.norm(U, axis=1, keepdims=True)
        S = U @ U.T
        return S[np.triu_indices(len(words), 1)]
    return float(np.corrcoef(sims(E1), sims(E2))[0, 1])


def neighbour_overlap(E1: pd.DataFrame, E2: pd.DataFrame, words, k: int = 10) -> float:
    """Average share of each word's k nearest neighbours that two embeddings agree on."""
    def nn_sets(E):
        U = E.loc[words].to_numpy()
        U = U / np.linalg.norm(U, axis=1, keepdims=True)
        S = U @ U.T
        np.fill_diagonal(S, -np.inf)
        return np.argsort(-S, axis=1)[:, :k]
    a, b = nn_sets(E1), nn_sets(E2)
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b)]))


def albums_for_word(A, W, word_idx: int, exclude_own: bool = True, min_degree: int = 1) -> np.ndarray:
    """Score every album by how strongly its *musical neighbours* are described with a word.

    score_i = (share of i's neighbours whose review uses the word) / (share of all reviews that use it).
    A score of 3 means the album's sound-alikes use the word three times as often as average.
    With ``exclude_own`` the albums whose own review uses the word get NaN, so the top results are
    albums that sound like the word without having been described with it.
    """
    A = sparse.csr_matrix(A)
    w = np.asarray(W[:, word_idx].toarray()).ravel().astype(float)
    deg = np.asarray(A.sum(1)).ravel()
    share = (A @ w) / np.maximum(deg, 1)
    score = share / w.mean()
    score[deg < min_degree] = np.nan
    if exclude_own:
        score[w > 0] = np.nan
    return score


def parallel_analysis(S_real: np.ndarray, S_null: np.ndarray, skip_first: bool = True) -> int:
    """Number of dimensions to keep: real singular values that exceed the largest null one.

    ``S_null`` holds singular values from embeddings built on shuffled features (one row per
    shuffle). The first component of both is the word-frequency direction, which is dropped,
    so the comparison starts at the second component. This is Horn's parallel analysis.
    """
    S_null = np.atleast_2d(S_null)
    start = 1 if skip_first else 0
    threshold = S_null[:, start].max()
    return int((S_real[start:] > threshold).sum())


def drop_frequency_dim(vectors: pd.DataFrame, dim: int) -> pd.DataFrame:
    """Drop the first SVD component (word frequency) and keep the next ``dim``."""
    return vectors.iloc[:, 1:1 + dim]


def unit_rows(E: pd.DataFrame) -> pd.DataFrame:
    A = E.to_numpy()
    return pd.DataFrame(A / np.linalg.norm(A, axis=1, keepdims=True), index=E.index, columns=E.columns)


def review_vectors(W, V: np.ndarray) -> np.ndarray:
    """Represent each review as the average vector of the words it uses."""
    W = sparse.csr_matrix(W, dtype=np.float64)
    n_words = np.maximum(np.asarray(W.sum(1)).ravel(), 1)
    return np.asarray(sparse.diags(1 / n_words) @ W @ V)


def grouped_folds(groups, n_folds: int = 5, seed: int = 0):
    """Yield (train_idx, test_idx) with every group (artist) entirely inside one fold."""
    codes = pd.Series(groups).astype("category").cat.codes.to_numpy()
    ug = np.random.default_rng(seed).permutation(np.unique(codes))
    fold_of = dict(zip(ug, np.arange(len(ug)) % n_folds))
    f = np.array([fold_of[c] for c in codes])
    for k in range(n_folds):
        yield np.where(f != k)[0], np.where(f == k)[0]


def heldout_prediction(W, X: pd.DataFrame, genres: pd.DataFrame, groups, vocab, k: int = 10, dim: int = 13,
                       n_folds: int = 5, seed: int = 0) -> pd.DataFrame:
    """Predict held-out albums' audio features from their review text.

    For each artist-grouped fold, everything that uses audio features (the album graph, the
    z-profiles) is computed on the training albums only. Each review is then represented as the
    average of its words' vectors and a ridge regression predicts the 9 features. Models:

    * genre tags                      - genre dummies only (no text)
    * text-only graph                 - graph embedding built on *shuffled* training features: it
                                        keeps the review co-occurrence structure but no audio signal
    * z-profiles                      - the 9-d word profiles from the first analysis
    * bag of words                    - ridge on all word indicators (the direct, high-dimensional model)
    * graph embedding                 - the method of this notebook
    * genre + graph embedding

    Returns a long table: fold, model, feature, R^2 (on the held-out fold).
    """
    from sklearn.linear_model import RidgeCV

    from .embedding import word_feature_embedding

    W = sparse.csr_matrix(W, dtype=np.float64)
    Y = X.to_numpy()
    Gm = genres.to_numpy(float)
    groups = np.asarray(groups)
    alphas = np.logspace(-3, 4, 15)
    rows = []
    for fold, (tr, te) in enumerate(grouped_folds(groups, n_folds, seed)):
        Xtr = X.iloc[tr].reset_index(drop=True)
        g = build(W[tr], Xtr, vocab, k=k, dim=dim + 1, groups=groups[tr], seed=seed)
        Vg = drop_frequency_dim(g.vectors, dim).to_numpy()
        perm = np.random.default_rng(seed + 100 + fold).permutation(len(tr))
        gn = build(W[tr], Xtr.iloc[perm].reset_index(drop=True), vocab, k=k, dim=dim + 1, groups=groups[tr], seed=seed)
        Vn = drop_frequency_dim(gn.vectors, dim).to_numpy()
        Vz = word_feature_embedding(W[tr], Xtr, vocab).z.to_numpy()
        feats = {
            "genre tags": Gm,
            "text-only graph": review_vectors(W, Vn),
            "z-profiles": review_vectors(W, Vz),
            "bag of words": W,
            "graph embedding": review_vectors(W, Vg),
            "genre + graph embedding": np.hstack([Gm, review_vectors(W, Vg)]),
        }
        for name, F in feats.items():
            m = RidgeCV(alphas=alphas).fit(F[tr], Y[tr])
            P = m.predict(F[te])
            r2 = 1 - ((Y[te] - P) ** 2).sum(0) / ((Y[te] - Y[te].mean(0)) ** 2).sum(0)
            rows += [{"fold": fold, "model": name, "feature": f, "r2": v} for f, v in zip(X.columns, r2)]
    return pd.DataFrame(rows)


def split_half_stability(W, X: pd.DataFrame, vocab, groups, words, dim: int = 13, k: int = 10,
                         n_splits: int = 3, seed: int = 0) -> pd.DataFrame:
    """Fit the embedding separately on two artist-disjoint halves and compare them.

    Reports the correlation of the two word-word cosine-similarity matrices (global geometry)
    and the average overlap of each word's 10 nearest neighbours (local detail), over ``words``.
    """
    W = sparse.csr_matrix(W)
    groups = np.asarray(groups)
    codes = pd.Series(groups).astype("category").cat.codes.to_numpy()
    ug = np.unique(codes)
    rows = []
    for s in range(n_splits):
        in_a = np.isin(codes, np.random.default_rng(seed + s).permutation(ug)[: len(ug) // 2])
        halves = []
        for idx in (np.where(in_a)[0], np.where(~in_a)[0]):
            g = build(W[idx], X.iloc[idx].reset_index(drop=True), vocab, k=k, dim=dim + 1, groups=groups[idx], seed=seed)
            halves.append(drop_frequency_dim(g.vectors, dim))
        rows.append({"split": s,
                     "similarity agreement": similarity_agreement(halves[0], halves[1], words),
                     "10-NN overlap": neighbour_overlap(halves[0], halves[1], words, 10)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Convenience wrappers used by final_analysis.ipynb
# --------------------------------------------------------------------------- #
@dataclass
class FittedGraph:
    vectors_all: pd.DataFrame   # all SVD components (component 1 = word frequency)
    S: np.ndarray               # singular values, real data
    S_null: np.ndarray          # singular values, one row per shuffled-feature graph
    dim: int                    # components kept (parallel analysis)
    E: pd.DataFrame             # word vectors: components 2 .. dim+1
    U: pd.DataFrame             # E scaled to unit length (for cosine similarity)


def fit_with_null(W, X: pd.DataFrame, vocab, groups, k: int = 10, dim: int = 60, n_null: int = 3, seed: int = 0) -> FittedGraph:
    """Graph embedding plus the shuffled-feature nulls that choose its dimension.

    The real embedding is album graph -> W^T A W -> PPMI -> truncated SVD (``dim`` components). Each null
    rebuilds everything after shuffling which album has which features (seeds 0 .. n_null-1). The kept
    dimension is the number of real singular values (after the first) above the largest null one.
    """
    A = album_knn_graph(X, k=k, groups=groups)
    vecs_all, S = svd_embedding(ppmi(word_graph(W, A)), vocab, dim=dim, seed=seed)
    S_null = np.array([build(W, X.iloc[np.random.default_rng(s).permutation(len(X))].reset_index(drop=True),
                             vocab, k=k, dim=dim, groups=groups, seed=seed).singular_values for s in range(n_null)])
    d = parallel_analysis(S, S_null)
    E = drop_frequency_dim(vecs_all, d)
    return FittedGraph(vecs_all, S, S_null, d, E, unit_rows(E))


def cluster_words(U: pd.DataFrame, n_clusters: int = 12, seed: int = 0):
    """k-means on unit-length word vectors (= clustering by cosine similarity).

    Returns (cluster label per word, each word's cosine similarity to its own cluster centre).
    """
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters, n_init=20, random_state=seed).fit(U)
    labels = pd.Series(km.labels_, index=U.index)
    centres = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    centre_sim = pd.Series((U.to_numpy() * centres[km.labels_]).sum(1), index=U.index)
    return labels, centre_sim


def tsne_map(U: pd.DataFrame, seed: int = 0, perplexity: float = 40) -> pd.DataFrame:
    """2-D t-SNE projection of word vectors (cosine metric). Only local neighbourhoods are meaningful."""
    from sklearn.manifold import TSNE
    xy = TSNE(2, metric="cosine", init="pca", perplexity=perplexity, random_state=seed).fit_transform(U.to_numpy())
    return pd.DataFrame(xy, index=U.index, columns=["x", "y"])
