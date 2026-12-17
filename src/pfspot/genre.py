"""Genre-specific word-feature embeddings.

For each genre g we compute, on the albums of that genre only,

    z^g_{w,j} = E[X_j | w appears, genre g] - E[X_j | w does not appear, genre g]

with the features re-standardised inside the genre, so every z is in
within-genre standard deviations. Because all genres share the same nine
feature axes, a word's profiles in two genres can be compared directly: there
is no rotation or alignment problem as there would be with learned embeddings.

On top of the per-genre estimates this module provides

* cross-genre agreement: correlation of z across shared words, raw and
  corrected for sampling noise using the known standard errors;
* heterogeneity tests: per (word, feature) Cochran's Q, and a per-word
  multivariate Q over all nine features that uses each word's full 9x9
  sampling covariance, both with Benjamini-Hochberg FDR;
* a pooled within-genre (genre-stratified) estimate, an alternative to
  residualising the features on genre;
* nearest-neighbour overlap between genres (Jaccard per word and an edge
  overlap for the whole kNN graph);
* a within-genre permutation null for calibrating the heterogeneity tests.

The tests assume the genre groups are disjoint, so by default each album is
assigned to exactly one genre (``genre_labels``). Overlapping groups would
share albums and make the per-genre estimates correlated.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sps
from scipy import stats

MISSING_GENRE = {"", "none", "(none)", "nan", "unknown"}


# --------------------------------------------------------------------------- #
# genre assignment
# --------------------------------------------------------------------------- #
def genre_labels(primary: pd.Series, G: pd.DataFrame | None = None, mode: str = "primary") -> pd.Series:
    """One genre label per album, or NaN if the album is left out.

    mode="primary"   : the first-listed Pitchfork genre (every tagged album is used).
    mode="exclusive" : only albums carrying exactly one tag (needs the multi-hot ``G``).
                       Cleaner groups, fewer albums; use it as a robustness check.
    """
    lab = primary.astype("object").copy()
    lab[lab.isna() | lab.astype(str).str.strip().str.lower().isin(MISSING_GENRE)] = np.nan
    if mode == "primary":
        return lab
    if mode == "exclusive":
        if G is None:
            raise ValueError("mode='exclusive' needs the multi-hot genre matrix G")
        single = G.sum(axis=1).to_numpy() == 1
        out = pd.Series(np.nan, index=primary.index, dtype="object")
        cols = np.asarray(G.columns)
        out[single] = cols[G.to_numpy()[single].argmax(axis=1)]
        out[out.astype(str).str.strip().str.lower().isin(MISSING_GENRE)] = np.nan
        return out
    raise ValueError(f"unknown mode {mode!r}")


# --------------------------------------------------------------------------- #
# core estimator on one group of albums
# --------------------------------------------------------------------------- #
def _bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values over the finite entries of p (any shape)."""
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    flat = p[ok]
    m = flat.size
    if m == 0:
        return q
    order = np.argsort(flat)
    ranked = flat[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


@dataclass
class _GroupStats:
    z: np.ndarray       # (V, F)
    se: np.ndarray      # (V, F)
    p: np.ndarray       # (V, F)
    n1: np.ndarray      # (V,)
    n: int
    cov: np.ndarray | None  # (V, F, F) sampling covariance of z, or None
    dof: np.ndarray     # (V, F) Welch-Satterthwaite degrees of freedom
    R: np.ndarray       # (F, F) feature correlation within the group


def _group_stats(D: sps.csr_matrix, X: np.ndarray, min_df: int, max_df: float,
                 standardize: bool, with_cov: bool) -> _GroupStats:
    """Welch difference in means for every word on one group of albums.

    Words with fewer than ``min_df`` albums on either side, or present in more
    than ``max_df`` of the group, get NaN.
    """
    n, F = X.shape
    X = X.astype(float)
    if standardize:
        sd = X.std(axis=0, ddof=0)
        sd[sd == 0] = 1.0
        X = (X - X.mean(axis=0)) / sd
    else:
        X = X - X.mean(axis=0)  # centring does not change z, improves numerics

    Dt = D.T.tocsr().astype(float)
    n1 = np.asarray(D.sum(axis=0)).ravel().astype(float)
    n0 = n - n1
    s1 = np.asarray(Dt @ X)                      # (V, F)
    q1 = np.asarray(Dt @ (X ** 2))
    tot, totq = X.sum(axis=0), (X ** 2).sum(axis=0)

    keep = (n1 >= min_df) & (n0 >= min_df) & (n1 <= max_df * n)
    with np.errstate(divide="ignore", invalid="ignore"):
        m1 = s1 / n1[:, None]
        m0 = (tot - s1) / n0[:, None]
        v1 = np.clip((q1 - n1[:, None] * m1 ** 2) / (n1[:, None] - 1), 0, None)
        v0 = np.clip(((totq - q1) - n0[:, None] * m0 ** 2) / (n0[:, None] - 1), 0, None)
        a, b = v1 / n1[:, None], v0 / n0[:, None]
        z = m1 - m0
        se = np.sqrt(a + b)
        # Welch-Satterthwaite degrees of freedom; t rather than normal because
        # within-genre groups can be as small as min_df
        dof = (a + b) ** 2 / (a ** 2 / (n1[:, None] - 1) + b ** 2 / (n0[:, None] - 1))
        p = 2 * stats.t.sf(np.abs(z / se), dof)
    z[~keep], se[~keep], p[~keep], dof[~keep] = np.nan, np.nan, np.nan, np.nan
    R = np.corrcoef(X, rowvar=False)

    cov = None
    if with_cov:
        # Cov(z_w) = Cov(X | w)/n1 + Cov(X | not w)/n0, built from sparse products
        XX = (X[:, :, None] * X[:, None, :]).reshape(n, F * F)
        c1 = np.asarray(Dt @ XX).reshape(-1, F, F)
        call = XX.sum(axis=0).reshape(F, F)
        with np.errstate(divide="ignore", invalid="ignore"):
            S1 = (c1 - n1[:, None, None] * m1[:, :, None] * m1[:, None, :]) / (n1[:, None, None] - 1)
            S0 = ((call - c1) - n0[:, None, None] * m0[:, :, None] * m0[:, None, :]) / (n0[:, None, None] - 1)
            cov = S1 / n1[:, None, None] + S0 / n0[:, None, None]
        cov[~keep] = np.nan
    return _GroupStats(z, se, p, n1, n, cov, dof, R)


# --------------------------------------------------------------------------- #
# the genre embedding
# --------------------------------------------------------------------------- #
@dataclass
class GenreEmbedding:
    genres: list[str]
    vocab: np.ndarray
    features: list[str]
    z: np.ndarray          # (G, V, F), NaN where a word is too rare in a genre
    se: np.ndarray         # (G, V, F)
    p: np.ndarray          # (G, V, F)
    q: np.ndarray          # (G, V, F), BH within each genre
    doc_freq: np.ndarray   # (G, V)
    n_albums: pd.Series    # albums per genre
    dof: np.ndarray = field(repr=False)        # (G, V, F) Welch dof
    R: np.ndarray = field(repr=False)          # (G, F, F) within-genre feature correlations
    cov: np.ndarray | None = field(default=None, repr=False)  # (G, V, F, F), only if with_cov

    def var(self, small_sample: bool = True) -> np.ndarray:
        """Sampling variance of z. With ``small_sample`` it is inflated by the
        t-distribution factor dof/(dof-2), so tests that treat z as normal stay
        calibrated for words seen in only a few dozen albums of a genre."""
        v = self.se ** 2
        if small_sample:
            with np.errstate(divide="ignore", invalid="ignore"):
                v = v * np.where(self.dof > 4, self.dof / (self.dof - 2), 2.0)
        return v

    # ---- accessors -------------------------------------------------------- #
    def _gi(self, genre: str) -> int:
        return self.genres.index(genre)

    def frame(self, genre: str, what: str = "z", dropna: bool = True) -> pd.DataFrame:
        """Word x feature table of ``what`` (z, se, p, q) for one genre."""
        out = pd.DataFrame(getattr(self, what)[self._gi(genre)], index=self.vocab, columns=self.features)
        return out.dropna(how="all") if dropna else out

    def significant(self, genre: str, alpha: float = 0.05) -> pd.DataFrame:
        return self.frame(genre, "q") < alpha

    def word(self, w: str, what: str = "z") -> pd.DataFrame:
        """Genre x feature table for one word."""
        i = int(np.flatnonzero(self.vocab == w)[0])
        return pd.DataFrame(getattr(self, what)[:, i, :], index=self.genres, columns=self.features)

    def coverage(self) -> pd.DataFrame:
        """Albums, usable words and significant pairs per genre."""
        rows = []
        for g in self.genres:
            zg = self.frame(g)
            rows.append({"genre": g, "albums": int(self.n_albums[g]), "words": len(zg),
                         "significant pairs (5% FDR)": int((self.frame(g, "q") < 0.05).to_numpy().sum()),
                         "words significant for >=1 feature": int((self.frame(g, "q") < 0.05).any(axis=1).sum())})
        return pd.DataFrame(rows).set_index("genre")

    def shared_words(self, genres: list[str] | None = None) -> np.ndarray:
        idx = [self._gi(g) for g in (genres or self.genres)]
        ok = np.all(np.isfinite(self.z[idx, :, 0]), axis=0)
        return self.vocab[ok]

    def long(self) -> pd.DataFrame:
        Gn, V, F = self.z.shape
        return pd.DataFrame({
            "genre": np.repeat(self.genres, V * F),
            "word": np.tile(np.repeat(self.vocab, F), Gn),
            "feature": np.tile(self.features, Gn * V),
            "z": self.z.ravel(), "se": self.se.ravel(), "p": self.p.ravel(), "q": self.q.ravel(),
            "doc_freq": np.repeat(self.doc_freq.ravel(), F),
        }).dropna(subset=["z"])


def genre_embedding(D, X: pd.DataFrame, vocab, labels: pd.Series, *, min_albums: int = 300,
                    min_df: int = 30, max_df: float = 0.5, standardize: bool = True,
                    with_cov: bool = False, genres: list[str] | None = None) -> GenreEmbedding:
    """Compute z^g_{w,j} separately for every genre with at least ``min_albums`` albums.

    D       : albums x words binary matrix (rows aligned with X and labels)
    X       : albums x features (already standardised globally; re-standardised
              within genre if ``standardize``)
    labels  : one genre per album (NaN = leave out), e.g. from ``genre_labels``
    min_df  : a word must appear in, and be absent from, at least this many albums
              of the genre. Lower than the global 100 because genres are smaller.
    """
    D = sps.csr_matrix(D)
    vocab = np.asarray(vocab)
    Xa = X.to_numpy(float)
    lab = pd.Series(np.asarray(labels, dtype=object))
    if not (D.shape[0] == len(Xa) == len(lab)):
        raise ValueError("D, X and labels must have the same number of rows")

    counts = lab.value_counts()
    if genres is None:
        genres = [g for g in counts.index if counts[g] >= min_albums]
    Gn, V, F = len(genres), len(vocab), Xa.shape[1]
    z, se, p = (np.full((Gn, V, F), np.nan) for _ in range(3))
    df_ = np.zeros((Gn, V))
    dof = np.full((Gn, V, F), np.nan)
    R = np.zeros((Gn, F, F))
    cov = np.full((Gn, V, F, F), np.nan) if with_cov else None
    for k, g in enumerate(genres):
        rows = np.flatnonzero((lab == g).to_numpy())
        s = _group_stats(D[rows], Xa[rows], min_df, max_df, standardize, with_cov)
        z[k], se[k], p[k], df_[k], dof[k], R[k] = s.z, s.se, s.p, s.n1, s.dof, s.R
        if with_cov:
            cov[k] = s.cov
    q = np.stack([_bh(p[k]) for k in range(Gn)]) if Gn else p.copy()
    return GenreEmbedding(list(genres), vocab, list(X.columns), z, se, p, q, df_,
                          counts.reindex(genres), dof, R, cov)


# --------------------------------------------------------------------------- #
# do genres agree?
# --------------------------------------------------------------------------- #
def cross_genre_agreement(emb: GenreEmbedding, feature: str | None = None,
                          corrected: bool = True) -> pd.DataFrame:
    """Genre x genre correlation of z across the words usable in both genres.

    With ``corrected``, the sampling noise in each z is removed from the variances
    using the standard errors: var_true = var_obs - mean(se^2). Because the genre
    groups are disjoint, the noise in z^g and z^h is independent and the
    covariance needs no correction. This is the disattenuated correlation; values
    near 1 mean the word's association with the feature is the same in both
    genres up to noise. It can exceed 1 slightly by chance; it is not clipped.

    ``feature=None`` averages the per-feature correlations (Fisher z).
    """
    feats = [feature] if feature else emb.features
    Gn = len(emb.genres)
    out = np.zeros((len(feats), Gn, Gn))
    for fi, f in enumerate(feats):
        j = emb.features.index(f)
        for a in range(Gn):
            for b in range(Gn):
                za, zb = emb.z[a, :, j], emb.z[b, :, j]
                ok = np.isfinite(za) & np.isfinite(zb)
                if ok.sum() < 20:
                    out[fi, a, b] = np.nan
                    continue
                x, y = za[ok], zb[ok]
                c = np.cov(x, y)
                vx, vy = c[0, 0], c[1, 1]
                if corrected:
                    vx = vx - np.mean(emb.se[a, ok, j] ** 2)
                    vy = vy - np.mean(emb.se[b, ok, j] ** 2)
                    if a == b:  # same sample: the covariance is all signal + noise
                        out[fi, a, b] = 1.0
                        continue
                out[fi, a, b] = c[0, 1] / np.sqrt(vx * vy) if vx > 0 and vy > 0 else np.nan
    if len(feats) == 1:
        res = out[0]
    else:
        res = np.tanh(np.nanmean(np.arctanh(np.clip(out, -0.999, 0.999)), axis=0))
    return pd.DataFrame(res, index=emb.genres, columns=emb.genres)


def signal_share(emb: GenreEmbedding) -> pd.DataFrame:
    """Genre x feature share of the spread of z across words that is real signal
    rather than sampling noise: 1 - mean(se^2) / var(z).

    The noise correction in ``cross_genre_agreement`` divides by the signal
    variance, so where this share is small the corrected correlation is unstable
    and can exceed 1.
    """
    out = np.full((len(emb.genres), len(emb.features)), np.nan)
    for g in range(len(emb.genres)):
        for j in range(len(emb.features)):
            z, se = emb.z[g, :, j], emb.se[g, :, j]
            ok = np.isfinite(z)
            if ok.sum() >= 20:
                out[g, j] = 1 - np.mean(se[ok] ** 2) / np.var(z[ok], ddof=1)
    return pd.DataFrame(out, index=emb.genres, columns=emb.features)


def agreement_by_feature(emb: GenreEmbedding, corrected: bool = True) -> pd.DataFrame:
    """For each feature: the mean, min and max off-diagonal cross-genre
    correlation, and the median signal share across genres."""
    rows = {}
    share = signal_share(emb).median()
    for f in emb.features:
        M = cross_genre_agreement(emb, f, corrected).to_numpy()
        off = M[~np.eye(len(M), dtype=bool)]
        rows[f] = {"mean": np.nanmean(off), "min": np.nanmin(off), "max": np.nanmax(off),
                   "median signal share": share[f]}
    return pd.DataFrame(rows).T


def detectable_effect(emb: GenreEmbedding, power: float = 0.8, alpha: float = 0.05) -> pd.Series:
    """Approximate smallest |z| each genre can detect for a typical word.

    Uses the median standard error over the genre's words and features and the
    usual two-sided formula se * (z_{1-alpha/2} + z_{power}). This is for a
    single test; after FDR correction the real threshold is somewhat higher.
    """
    k = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return pd.Series([np.nanmedian(emb.se[g]) * k for g in range(len(emb.genres))],
                     index=emb.genres, name="detectable |z| (80% power)")


# --------------------------------------------------------------------------- #
# which words change meaning across genres?
# --------------------------------------------------------------------------- #
def heterogeneity(emb: GenreEmbedding, min_genres: int = 3, small_sample: bool = True) -> pd.DataFrame:
    """Per (word, feature) fixed-effect meta-analysis across genres.

    Returns, for every word-feature pair defined in at least ``min_genres`` genres:
    pooled z (inverse-variance weighted mean of the within-genre z), its SE and p,
    Cochran's Q, I^2 (share of the spread beyond noise), the heterogeneity p and
    BH q, and the genres with the highest and lowest z.
    """
    z, w = emb.z, 1.0 / emb.var(small_sample)
    ok = np.isfinite(z) & np.isfinite(w)
    w = np.where(ok, w, 0.0)
    zz = np.where(ok, z, 0.0)
    k = ok.sum(axis=0)                                   # (V, F)
    sw = w.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        pooled = (w * zz).sum(axis=0) / sw
        Q = (w * (zz - pooled) ** 2).sum(axis=0)
        I2 = np.clip((Q - (k - 1)) / Q, 0, 1)
        pooled_se = 1 / np.sqrt(sw)
    p_het = stats.chi2.sf(Q, np.maximum(k - 1, 1))
    p_pool = 2 * stats.norm.sf(np.abs(pooled / pooled_se))
    valid = k >= min_genres
    p_het[~valid] = np.nan
    p_pool[~valid] = np.nan

    zmax = np.where(ok, z, -np.inf)
    zmin = np.where(ok, z, np.inf)
    G = np.asarray(emb.genres)
    V, F = valid.shape
    df = pd.DataFrame({
        "word": np.repeat(emb.vocab, F), "feature": np.tile(emb.features, V),
        "n_genres": k.ravel(), "pooled_z": pooled.ravel(), "pooled_se": pooled_se.ravel(),
        "pooled_p": p_pool.ravel(), "Q": Q.ravel(), "I2": I2.ravel(), "het_p": p_het.ravel(),
        "z_max": zmax.max(axis=0).ravel(), "genre_max": G[zmax.argmax(axis=0)].ravel(),
        "z_min": zmin.min(axis=0).ravel(), "genre_min": G[zmin.argmin(axis=0)].ravel(),
    })
    df = df[valid.ravel()].reset_index(drop=True)
    df["het_q"] = _bh(df["het_p"].to_numpy())
    df["pooled_q"] = _bh(df["pooled_p"].to_numpy())
    df["range"] = df["z_max"] - df["z_min"]
    return df


def sign_flips(het: pd.DataFrame, emb: GenreEmbedding, alpha: float = 0.05) -> pd.DataFrame:
    """Word-feature pairs that are significantly positive in one genre and
    significantly negative in another (each at ``alpha`` within-genre FDR)."""
    pos = np.where(emb.q < alpha, emb.z > 0, False)
    neg = np.where(emb.q < alpha, emb.z < 0, False)
    flip = pos.any(axis=0) & neg.any(axis=0)                  # (V, F)
    vi, fi = np.nonzero(flip)
    G = np.asarray(emb.genres)
    rows = []
    for v, f in zip(vi, fi):
        rows.append({"word": emb.vocab[v], "feature": emb.features[f],
                     "positive in": ", ".join(G[pos[:, v, f]]), "negative in": ", ".join(G[neg[:, v, f]])})
    out = pd.DataFrame(rows, columns=["word", "feature", "positive in", "negative in"])
    if len(out):
        out = out.merge(het[["word", "feature", "Q", "het_q"]], on=["word", "feature"], how="left")
        out = out.sort_values("Q", ascending=False).reset_index(drop=True)
    return out


def multivariate_heterogeneity(emb: GenreEmbedding, min_genres: int = 3, cov: str = "structured",
                               small_sample: bool = True, ridge: float = 1e-6) -> pd.DataFrame:
    """Per-word test of whether the whole 9-dimensional profile differs across genres.

    Features are correlated, so summing the per-feature Q statistics would
    overcount. Instead, with S_g the sampling covariance of z_g,

        zbar = (sum_g S_g^-1)^-1 sum_g S_g^-1 z_g
        Q    = sum_g (z_g - zbar)' S_g^-1 (z_g - zbar)  ~  chi2(F (k-1))

    cov="structured" (default): S_g = diag(sd) R_g diag(sd), with sd the word's
        per-feature standard errors and R_g the genre's feature correlation
        matrix. Under the null the word is unrelated to the features, so R_g is
        the right correlation, and only F variances per word are estimated.
    cov="word": the word's own estimated 9x9 covariance (needs with_cov=True).
        Fully general but anti-conservative when a word appears in few albums,
        because a 9x9 matrix estimated from ~30 albums is noisy.
    """
    Gn, V, F = emb.z.shape
    if cov == "word" and emb.cov is None:
        raise ValueError("cov='word' needs the embedding computed with with_cov=True")
    var = emb.var(small_sample)
    eye = np.eye(F)
    rows = []
    for v in range(V):
        gs = [g for g in range(Gn) if np.all(np.isfinite(emb.z[g, v])) and np.all(np.isfinite(var[g, v]))]
        if len(gs) < min_genres:
            continue
        P, Pz = [], []
        for g in gs:
            if cov == "word":
                S = emb.cov[g, v] * (var[g, v] / emb.se[g, v] ** 2).mean()
            else:
                sd = np.sqrt(var[g, v])
                S = emb.R[g] * np.outer(sd, sd)
            S = S + ridge * np.trace(S) / F * eye
            Pi = np.linalg.inv(S)
            P.append(Pi)
            Pz.append(Pi @ emb.z[g, v])
        zbar = np.linalg.solve(np.sum(P, axis=0), np.sum(Pz, axis=0))
        Q = float(sum((emb.z[g, v] - zbar) @ Pi @ (emb.z[g, v] - zbar) for g, Pi in zip(gs, P)))
        dof = F * (len(gs) - 1)
        rows.append({"word": emb.vocab[v], "n_genres": len(gs), "Q": Q, "dof": dof,
                     "Q_over_dof": Q / dof, "p": stats.chi2.sf(Q, dof)})
    out = pd.DataFrame(rows, columns=["word", "n_genres", "Q", "dof", "Q_over_dof", "p"])
    out["q"] = _bh(out["p"].to_numpy())
    return out.sort_values("Q_over_dof", ascending=False).reset_index(drop=True)


def pooled_embedding(het: pd.DataFrame) -> pd.DataFrame:
    """Word x feature table of the pooled within-genre z (genre-stratified estimate)."""
    return het.pivot(index="word", columns="feature", values="pooled_z")


# --------------------------------------------------------------------------- #
# neighbourhoods
# --------------------------------------------------------------------------- #
def _unit(A: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(A, axis=1, keepdims=True)
    n[n == 0] = 1
    return A / n


def nearest_in_genre(emb: GenreEmbedding, word: str, genre: str, k: int = 8,
                     words: np.ndarray | None = None) -> pd.Series:
    """Cosine nearest neighbours of ``word`` inside one genre's embedding.

    ``words`` restricts the candidate set (e.g. words significant in that genre).
    """
    Z = emb.frame(genre)
    if words is not None:
        Z = Z.loc[Z.index.intersection(pd.Index(words).union([word]))]
    if word not in Z.index:
        return pd.Series(dtype=float)
    U = _unit(Z.to_numpy())
    sim = U @ U[Z.index.get_loc(word)]
    s = pd.Series(sim, index=Z.index).drop(word)
    return s.nlargest(k)


def knn_sets(Z: pd.DataFrame, k: int) -> dict[str, set]:
    k = min(k, len(Z) - 1)
    U = _unit(Z.to_numpy())
    S = U @ U.T
    np.fill_diagonal(S, -np.inf)
    idx = np.argpartition(-S, k, axis=1)[:, :k]
    names = Z.index.to_numpy()
    return {names[i]: set(names[idx[i]]) for i in range(len(names))}


def neighbour_overlap(emb: GenreEmbedding, g: str, h: str, k: int = 10,
                      words: np.ndarray | None = None) -> tuple[pd.Series, float, float]:
    """Compare the kNN graphs of two genres on their shared words.

    Returns (per-word Jaccard of neighbour sets, edge overlap of the two
    undirected kNN graphs = shared edges / union of edges, chance-level Jaccard
    for random neighbour sets of size k).
    """
    shared = emb.shared_words([g, h])
    if words is not None:
        shared = np.intersect1d(shared, words)
    if len(shared) < 3 * k:
        return pd.Series(dtype=float, name=f"{g} vs {h}"), np.nan, np.nan
    A = knn_sets(emb.frame(g).loc[shared], k)
    B = knn_sets(emb.frame(h).loc[shared], k)
    jac = pd.Series({w: len(A[w] & B[w]) / len(A[w] | B[w]) for w in shared}, name=f"{g} vs {h}")
    ea = {frozenset((u, v)) for u, ns in A.items() for v in ns}
    eb = {frozenset((u, v)) for u, ns in B.items() for v in ns}
    edge = len(ea & eb) / len(ea | eb)
    n = len(shared) - 1
    p = k / n  # chance that a given word is in a random k-set
    exp_inter = k * p
    chance = exp_inter / (2 * k - exp_inter)
    return jac, edge, chance


def neighbour_overlap_matrix(emb: GenreEmbedding, k: int = 10, words: np.ndarray | None = None) -> pd.DataFrame:
    """Genre x genre edge overlap of kNN graphs (each pair on its own shared words)."""
    Gn = len(emb.genres)
    M = np.eye(Gn)
    for a in range(Gn):
        for b in range(a + 1, Gn):
            _, e, _ = neighbour_overlap(emb, emb.genres[a], emb.genres[b], k, words)
            M[a, b] = M[b, a] = e
    return pd.DataFrame(M, index=emb.genres, columns=emb.genres)


# --------------------------------------------------------------------------- #
# calibration
# --------------------------------------------------------------------------- #
def heterogeneity_null(D, X: pd.DataFrame, vocab, labels: pd.Series, n_perm: int = 5, seed: int = 0,
                       alpha: float = 0.05, **kw) -> pd.DataFrame:
    """Shuffle the feature rows *within each genre* and rerun the per-genre
    embedding and the heterogeneity test.

    This keeps genre sizes, word frequencies within genre and the feature
    correlations, but breaks every word-sound link, so the true z is 0 in every
    genre and there is no real heterogeneity. A calibrated procedure should
    report close to zero discoveries.
    """
    rng = np.random.default_rng(seed)
    lab = np.asarray(labels, dtype=object)
    Xa = X.to_numpy()
    kw.setdefault("with_cov", False)
    rows = []
    for r in range(n_perm):
        Xp = Xa.copy()
        for g in pd.unique(lab[pd.notna(lab)]):
            idx = np.flatnonzero(lab == g)
            Xp[idx] = Xa[rng.permutation(idx)]
        e = genre_embedding(D, pd.DataFrame(Xp, columns=X.columns), vocab, labels, **kw)
        h = heterogeneity(e)
        rows.append({"perm": r,
                     "within-genre significant pairs": int(np.nansum(e.q < alpha)),
                     "heterogeneous pairs (het_q<alpha)": int((h.het_q < alpha).sum()),
                     "pooled significant pairs": int((h.pooled_q < alpha).sum()),
                     "tests": len(h),
                     "mean het p": float(h.het_p.mean())})
    return pd.DataFrame(rows)
