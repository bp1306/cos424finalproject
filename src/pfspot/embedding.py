r"""The word-feature discrimination embedding.

For every word :math:`w` and standardised audio feature :math:`X_j`

.. math::

    z_{w,j} = E[X_j \mid w \text{ appears}] - E[X_j \mid w \text{ does not appear}]

Because each :math:`X_j` is standardised across albums, :math:`z_{w,j}` is in
units of standard deviations (a standardised mean difference). Stacking over
features gives each word a vector :math:`z_{w,\cdot}\in\mathbb{R}^p`.

Everything here is computed for *all* words at once with two sparse matrix
products (``D.T @ X`` and ``D.T @ X**2``), so the whole vocabulary takes well
under a second.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse, stats


@dataclass
class WordEmbedding:
    """Word x feature tables. All DataFrames share index (=words) and columns (=features)."""

    z: pd.DataFrame          # mean difference (the embedding)
    se: pd.DataFrame         # Welch standard error of z
    t: pd.DataFrame          # z / se
    q: pd.DataFrame          # Benjamini-Hochberg adjusted p-values (over all word-feature pairs)
    doc_freq: pd.Series      # number of reviews containing the word

    def significant(self, alpha: float = 0.05) -> pd.DataFrame:
        return self.q < alpha

    def top_words(self, feature: str, k: int = 15, alpha: float = 0.05) -> pd.DataFrame:
        """Most positive and most negative significant words for one feature."""
        ok = self.q[feature] < alpha
        z = self.z.loc[ok, feature].sort_values()
        out = pd.concat([z.tail(k)[::-1], z.head(k)])
        return pd.DataFrame({"z": out, "doc_freq": self.doc_freq[out.index], "q": self.q.loc[out.index, feature]})

    def long(self) -> pd.DataFrame:
        """Tidy (word, feature, z, se, t, q) table."""
        parts = {k: getattr(self, k).stack() for k in ("z", "se", "t", "q")}
        df = pd.DataFrame(parts).reset_index()
        df.columns = ["word", "feature", "z", "se", "t", "q"]
        return df.merge(self.doc_freq.rename("doc_freq"), left_on="word", right_index=True)


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values) for a flat array."""
    p = np.asarray(p, float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def word_feature_embedding(D: sparse.spmatrix, X: pd.DataFrame, vocab) -> WordEmbedding:
    """Compute :math:`z_{w,j}` plus Welch standard errors / t-statistics / FDR q-values.

    Parameters
    ----------
    D : (n, V) binary sparse matrix, D[i, w] = 1 iff word w occurs in review i
    X : (n, p) DataFrame of *standardised* features, rows aligned with D
    vocab : length-V array of words
    """
    D = sparse.csr_matrix(D, dtype=np.float64)
    Xv = X.to_numpy(np.float64)
    n = Xv.shape[0]

    n1 = np.asarray(D.sum(0)).ravel()[:, None]          # (V,1) docs containing w
    n0 = n - n1                                          # docs not containing w
    s1 = np.asarray(D.T @ Xv)                            # (V,p) sum of X over docs with w
    ss1 = np.asarray(D.T @ Xv**2)                        # (V,p) sum of X^2 over docs with w
    s_all, ss_all = Xv.sum(0), (Xv**2).sum(0)
    s0, ss0 = s_all - s1, ss_all - ss1

    m1, m0 = s1 / n1, s0 / n0
    v1 = (ss1 - n1 * m1**2) / (n1 - 1)                   # unbiased within-group variances
    v0 = (ss0 - n0 * m0**2) / (n0 - 1)
    z = m1 - m0
    se = np.sqrt(v1 / n1 + v0 / n0)
    t = z / se
    p = 2 * stats.norm.sf(np.abs(t))                     # n1 >= min_df >> 30, so normal approx is fine
    q = bh_fdr(p.ravel()).reshape(p.shape)

    idx, cols = pd.Index(vocab, name="word"), X.columns
    mk = lambda a: pd.DataFrame(a, index=idx, columns=cols)
    return WordEmbedding(z=mk(z), se=mk(se), t=mk(t), q=mk(q), doc_freq=pd.Series(n1.ravel().astype(int), index=idx))


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
def permutation_null(D, X: pd.DataFrame, vocab, n_perm: int = 5, alpha: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """Shuffle albums' feature rows (breaking the text<->audio link) and count 'significant' pairs.

    Shuffling whole rows keeps the correlations among the features and the co-occurrence
    structure among words intact, so this checks the FDR procedure under the data's real
    dependence structure. With no true signal, a calibrated test should give ~0 discoveries.
    Returns one row per permutation with the total and the per-feature discovery counts.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_perm):
        Xp = X.iloc[rng.permutation(len(X))].reset_index(drop=True)
        emb = word_feature_embedding(D, Xp, vocab)
        sig = emb.q < alpha
        row = {"perm": b, "n_significant": int(sig.to_numpy().sum()), "max_abs_z": float(emb.z.abs().to_numpy().max())}
        row.update({f: int(v) for f, v in sig.sum().items()})
        rows.append(row)
    return pd.DataFrame(rows)


def split_half_reliability(D, X: pd.DataFrame, vocab, n_splits: int = 10, seed: int = 0, groups=None) -> pd.DataFrame:
    """How reproducible is z_{w,j}? Split albums in half at random, compute z on each half,
    and correlate the two estimates across words (per feature). Spearman-Brown corrects the
    half-sample correlation up to the full-sample reliability: rel = 2r / (1 + r).

    If ``groups`` is given (e.g. artist names), whole groups are assigned to a half, so the
    same artist never appears on both sides. That guards against reliability being inflated
    by artist-specific vocabulary repeating across an artist's reviews.
    """
    rng = np.random.default_rng(seed)
    D = sparse.csr_matrix(D)
    n = D.shape[0]
    codes = None if groups is None else pd.Series(groups).astype("category").cat.codes.to_numpy()
    out = []
    for s in range(n_splits):
        if codes is None:
            in_a = np.zeros(n, bool)
            in_a[rng.permutation(n)[: n // 2]] = True
        else:
            ug = np.unique(codes)
            in_a = np.isin(codes, rng.permutation(ug)[: len(ug) // 2])
        a, b = np.where(in_a)[0], np.where(~in_a)[0]
        za = word_feature_embedding(D[a], X.iloc[a].reset_index(drop=True), vocab).z
        zb = word_feature_embedding(D[b], X.iloc[b].reset_index(drop=True), vocab).z
        for f in X.columns:
            r = np.corrcoef(za[f], zb[f])[0, 1]
            out.append({"split": s, "feature": f, "r_half": r, "reliability": 2 * r / (1 + r)})
    return pd.DataFrame(out)


def nearest_words(z: pd.DataFrame, word: str, k: int = 10, min_norm: float = 0.0) -> pd.Series:
    """Cosine-similarity neighbours of ``word`` in the z-embedding."""
    Z = z[np.linalg.norm(z, axis=1) > min_norm]
    U = Z.to_numpy() / np.linalg.norm(Z.to_numpy(), axis=1, keepdims=True)
    u = z.loc[word].to_numpy()
    u = u / np.linalg.norm(u)
    sims = pd.Series(U @ u, index=Z.index).drop(word, errors="ignore")
    return sims.sort_values(ascending=False).head(k)


def embedding_pca(z: pd.DataFrame, n_components: int = 2):
    """PCA of the word vectors. Returns (scores DataFrame, loadings DataFrame, explained variance ratio).

    No re-scaling: every column is already in SD units, so PCA on the raw z keeps that common scale.
    """
    Zc = z - z.mean()
    U, S, Vt = np.linalg.svd(Zc.to_numpy(), full_matrices=False)
    pcs = [f"PC{i + 1}" for i in range(n_components)]
    scores = pd.DataFrame(U[:, :n_components] * S[:n_components], index=z.index, columns=pcs)
    loadings = pd.DataFrame(Vt[:n_components].T, index=z.columns, columns=pcs)
    evr = S**2 / (S**2).sum()
    return scores, loadings, evr[:n_components]
