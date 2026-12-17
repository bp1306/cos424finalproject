"""Robustness checks for the final analysis.

* ``uncertain_title_mask``     albums whose Spotify match is uncertain: their (normalised) title
                               belongs to more than one artist in the Spotify CSV, so a title-only
                               lookup could have picked the wrong record
* ``compare_profiles``         recompute the word-feature profiles without those albums and
                               compare them with the full-sample profiles
* ``heldout_prediction_strict``  held-out prediction in which *everything* that depends on the
                               audio data is fitted on the training albums only: the rank-normal
                               transform of features and targets, the album graph, and the number
                               of graph dimensions (parallel analysis inside each split)
* ``artist_splits`` / ``chronological_split``  the two evaluation designs
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse, stats

from . import graph as gr
from .data import normalize_key
from .embedding import word_feature_embedding


# --------------------------------------------------------------------------- #
# Uncertain Spotify matches
# --------------------------------------------------------------------------- #
def uncertain_title_mask(sp: pd.DataFrame, df: pd.DataFrame, pf: pd.DataFrame | None = None) -> pd.Series:
    """True for albums in ``df`` whose Spotify match is uncertain.

    Two groups: (1) title collisions, where the normalised title belongs to more than one
    artist in the Spotify CSV (or in the full Pitchfork database ``pf``), and (2) self-titled
    albums, where a title-only lookup is especially likely to land on another record.
    Visible collisions with identical feature vectors were already removed during cleaning.
    """
    parts = [pd.DataFrame({"t": sp["album"].map(normalize_key), "a": sp["artist"].map(normalize_key)})]
    if pf is not None:
        parts.append(pd.DataFrame({"t": pf["title"].map(normalize_key), "a": pf["artist"].map(normalize_key)}))
    t = pd.concat(parts).drop_duplicates()
    n_artists = t.groupby("t")["a"].nunique()
    shared = set(n_artists[n_artists > 1].index)
    title = df["title"].map(normalize_key)
    collision = title.isin(shared)
    self_titled = title == df["artist"].map(normalize_key)
    return pd.DataFrame({"title collision": collision, "self-titled": self_titled,
                         "uncertain_match": collision | self_titled})


def compare_profiles(D, X_full: pd.DataFrame, X_sub: pd.DataFrame, keep: np.ndarray, vocab, alpha: float = 0.05):
    """Word-feature profiles on all albums vs on the subset ``keep`` (X_sub re-standardised on the subset).

    Returns a per-feature table: correlation of z across words, and significant-word counts.
    """
    keep = np.asarray(keep, bool)
    D = sparse.csr_matrix(D)
    full = word_feature_embedding(D, X_full, vocab)
    sub = word_feature_embedding(D[keep], X_sub.reset_index(drop=True), vocab)
    ok = np.isfinite(sub.z).all(axis=1)          # words that still occur in the subset
    rows = {}
    for f in X_full.columns:
        rows[f] = {
            "r(z full, z subset)": np.corrcoef(full.z.loc[ok, f], sub.z.loc[ok, f])[0, 1],
            "significant words (full)": int((full.q[f] < alpha).sum()),
            "significant words (subset)": int((sub.q[f] < alpha).sum()),
            "sign agreement (sig. in full)": float((np.sign(full.z.loc[ok & (full.q[f] < alpha), f])
                                                   == np.sign(sub.z.loc[ok & (full.q[f] < alpha), f])).mean()),
        }
    return pd.DataFrame(rows).T, full, sub


# --------------------------------------------------------------------------- #
# Transforms fitted on training data only
# --------------------------------------------------------------------------- #
def rank_normal_fit_transform(train: pd.DataFrame, test: pd.DataFrame):
    """Rank-normal transform fitted on ``train``; ``test`` is mapped through the training ranks.

    Training values get Phi^-1((rank - 0.5) / n). A test value gets the same transform of its
    (mid-)position among the sorted training values, so no test information enters the scale.
    """
    out_tr, out_te = {}, {}
    n = len(train)
    for c in train.columns:
        tr = train[c].to_numpy(float)
        out_tr[c] = stats.norm.ppf((stats.rankdata(tr) - 0.5) / n)
        s = np.sort(tr)
        te = test[c].to_numpy(float)
        pos = (np.searchsorted(s, te, "left") + np.searchsorted(s, te, "right")) / 2
        out_te[c] = stats.norm.ppf(np.clip(pos, 0.5, n - 0.5) / n)
    return (pd.DataFrame(out_tr, index=train.index), pd.DataFrame(out_te, index=test.index))


# --------------------------------------------------------------------------- #
# Evaluation designs
# --------------------------------------------------------------------------- #
def artist_splits(groups, n_folds: int = 5, seed: int = 0):
    return [(f"artist fold {k}", tr, te) for k, (tr, te) in enumerate(gr.grouped_folds(groups, n_folds, seed))]


def chronological_split(dates: pd.Series, test_frac: float = 0.2):
    """Train on the earliest (1 - test_frac) of reviews, test on the most recent ones."""
    d = pd.to_datetime(dates).to_numpy()
    cut = np.quantile(d.astype("int64"), 1 - test_frac)
    tr = np.where(d.astype("int64") < cut)[0]
    te = np.where(d.astype("int64") >= cut)[0]
    return [("chronological", tr, te)]


# --------------------------------------------------------------------------- #
# Strict held-out prediction
# --------------------------------------------------------------------------- #
def heldout_prediction_strict(W, raw: pd.DataFrame, genres: pd.DataFrame, groups, vocab, splits,
                              k: int = 10, max_dim: int = 40, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Like ``graph.heldout_prediction`` but with no information from test albums anywhere.

    Per split: rank-normal features/targets fitted on training albums; real and shuffled album
    graphs built on training albums; the graph dimension chosen by parallel analysis
    (real vs shuffled spectrum) on training albums. The test set is also scored on the
    subset of albums whose artist never appears in training ("unseen artists"), which matters
    for the chronological split where artists can span both periods.

    Returns (scores long table, per-split info table).
    """
    from sklearn.linear_model import RidgeCV

    W = sparse.csr_matrix(W, dtype=np.float64)
    Gm = genres.to_numpy(float)
    groups = np.asarray(groups)
    alphas = np.logspace(-3, 4, 15)
    rows, info = [], []
    for name, tr, te in splits:
        Ytr_df, Yte_df = rank_normal_fit_transform(raw.iloc[tr], raw.iloc[te])
        Ytr, Yte = Ytr_df.to_numpy(), Yte_df.to_numpy()
        Xtr = Ytr_df.reset_index(drop=True)
        g = gr.build(W[tr], Xtr, vocab, k=k, dim=max_dim, groups=groups[tr], seed=seed)
        perm = np.random.default_rng(seed + 100).permutation(len(tr))
        gnull = gr.build(W[tr], Xtr.iloc[perm].reset_index(drop=True), vocab, k=k, dim=max_dim,
                         groups=groups[tr], seed=seed)
        dim = gr.parallel_analysis(g.singular_values, gnull.singular_values)
        Vg = gr.drop_frequency_dim(g.vectors, dim).to_numpy()
        Vn = gr.drop_frequency_dim(gnull.vectors, dim).to_numpy()
        Vz = word_feature_embedding(W[tr], Xtr, vocab).z.to_numpy()
        feats = {
            "genre tags": Gm,
            "text-only graph": gr.review_vectors(W, Vn),
            "z-profiles": gr.review_vectors(W, Vz),
            "bag of words": W,
            "graph embedding": gr.review_vectors(W, Vg),
            "genre + graph embedding": np.hstack([Gm, gr.review_vectors(W, Vg)]),
        }
        unseen = ~np.isin(groups[te], groups[tr])
        info.append({"split": name, "n_train": len(tr), "n_test": len(te),
                     "n_test_unseen_artists": int(unseen.sum()), "graph_dim": dim})
        for mname, F in feats.items():
            m = RidgeCV(alphas=alphas).fit(F[tr], Ytr)
            P = m.predict(F[te])
            for subset, sel in [("all test albums", np.ones(len(te), bool)), ("unseen artists", unseen)]:
                if sel.sum() < 50:
                    continue
                y, p = Yte[sel], P[sel]
                r2 = 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
                rows += [{"split": name, "subset": subset, "model": mname, "feature": f, "r2": v}
                         for f, v in zip(raw.columns, r2)]
    return pd.DataFrame(rows), pd.DataFrame(info)


def range_anomalies(df: pd.DataFrame, D, vocab, features) -> tuple[pd.DataFrame, dict]:
    """Albums with an impossible value of a 0-1 feature, and the effect of dropping them on the profiles.

    An album average that includes a track-level -1 'missing' code can dip below 0 without
    being caught by the cleaning rules (which only see whole-album -1 rows).
    """
    from .preprocess import standardize
    unit = [f for f in features if f not in ("loudness", "tempo")]
    bad = df[(~df[unit].apply(lambda c: c.between(0, 1))).any(axis=1)]
    full = word_feature_embedding(D, standardize(df, features), vocab)
    keep = ~df.index.isin(bad.index)
    sub = word_feature_embedding(sparse.csr_matrix(D)[np.where(keep)[0]], standardize(df[keep], features).reset_index(drop=True), vocab)
    effect = {"albums dropped": len(bad),
              "significant pairs (all albums)": int((full.q < 0.05).to_numpy().sum()),
              "significant pairs (anomalies dropped)": int((sub.q < 0.05).to_numpy().sum()),
              "min correlation of z across features": float(min(np.corrcoef(full.z[f], sub.z[f])[0, 1] for f in features))}
    return bad[["artist", "title"] + features], effect
