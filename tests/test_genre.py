"""Correctness and calibration tests for pfspot.genre on synthetic data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sps
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pfspot import genre as gn  # noqa: E402

FEATS = ["f0", "f1", "f2"]


def make_data(seed=0, n_per=800, genres=("rock", "rap", "folk"), V=60, effect=0.0, flip_word=None):
    """Albums with correlated features; word w is present with prob depending on
    the features only through planted effects."""
    rng = np.random.default_rng(seed)
    labels, Xs, Ds = [], [], []
    C = np.array([[1, .5, 0], [.5, 1, -.3], [0, -.3, 1]])
    L = np.linalg.cholesky(C)
    for gi, g in enumerate(genres):
        X = rng.standard_normal((n_per, 3)) @ L.T + gi * 0.7  # genres differ in means
        logits = np.full((n_per, V), -1.5) + rng.normal(0, .5, V)
        logits[:, 0] += effect * X[:, 0]                  # word 0: same effect in every genre
        if flip_word is not None:
            sign = 1 if gi == 0 else -1
            logits[:, flip_word] += sign * 1.2 * X[:, 1]  # flips between genre 0 and the rest
        P = 1 / (1 + np.exp(-logits))
        Ds.append(rng.random((n_per, V)) < P)
        Xs.append(X)
        labels += [g] * n_per
    D = sps.csr_matrix(np.vstack(Ds).astype(float))
    X = pd.DataFrame(np.vstack(Xs), columns=FEATS)
    return D, X, np.array([f"w{i}" for i in range(V)]), pd.Series(labels)


def test_matches_naive_loop():
    D, X, vocab, lab = make_data(V=15)
    e = gn.genre_embedding(D, X, vocab, lab, min_albums=100, min_df=20, with_cov=True)
    Dd = D.toarray().astype(bool)
    for gi, g in enumerate(e.genres):
        rows = (lab == g).to_numpy()
        Xg = X[rows].to_numpy()
        Xg = (Xg - Xg.mean(0)) / Xg.std(0)
        for v in range(len(vocab)):
            m = Dd[rows, v]
            for j in range(3):
                a, b = Xg[m, j], Xg[~m, j]
                z = a.mean() - b.mean()
                se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
                t = stats.ttest_ind(a, b, equal_var=False)
                assert np.isclose(e.z[gi, v, j], z)
                assert np.isclose(e.se[gi, v, j], se)
                assert np.isclose(e.p[gi, v, j], t.pvalue, rtol=1e-6)
            # sampling covariance diagonal equals se^2
            assert np.allclose(np.diag(e.cov[gi, v]), e.se[gi, v] ** 2)


def test_min_df_masks_rare_words():
    D, X, vocab, lab = make_data(V=10)
    D = D.tolil()
    D[:, 3] = 0
    D[:5, 3] = 1
    e = gn.genre_embedding(sps.csr_matrix(D), X, vocab, lab, min_albums=100, min_df=20)
    assert np.isnan(e.z[:, 3]).all()


def test_planted_flip_is_detected():
    D, X, vocab, lab = make_data(seed=1, effect=0.8, flip_word=5)
    e = gn.genre_embedding(D, X, vocab, lab, min_albums=100, min_df=30)
    het = gn.heterogeneity(e)
    row = het[(het.word == "w5") & (het.feature == "f1")].iloc[0]
    assert row.het_q < 1e-6 and row.I2 > 0.9
    # consistent effect: strongly pooled, not heterogeneous
    row0 = het[(het.word == "w0") & (het.feature == "f0")].iloc[0]
    assert row0.pooled_q < 1e-6 and row0.het_p > 0.001
    flips = gn.sign_flips(het, e)
    assert ((flips.word == "w5") & (flips.feature == "f1")).any()
    mv = gn.multivariate_heterogeneity(e)
    assert mv.iloc[0].word == "w5"


def test_null_is_calibrated():
    D, X, vocab, lab = make_data(seed=2, V=80)
    e = gn.genre_embedding(D, X, vocab, lab, min_albums=100, min_df=30)
    het = gn.heterogeneity(e)
    # p-values roughly uniform under the null
    assert stats.kstest(het.het_p, "uniform").pvalue > 0.01
    assert (het.het_q < 0.05).sum() <= 2
    mv = gn.multivariate_heterogeneity(e)
    assert stats.kstest(mv.p, "uniform").pvalue > 0.01


def test_noise_corrected_agreement():
    # many words with the same true effect in every genre -> corrected corr near 1
    rng = np.random.default_rng(3)
    V, n = 120, 1500
    beta = rng.normal(0, .5, V)
    labels, Xs, Ds = [], [], []
    for g in ["a", "b"]:
        Xg = rng.standard_normal((n, 3))
        P = 1 / (1 + np.exp(-(-1.2 + Xg[:, [0]] * beta)))
        Ds.append(rng.random((n, V)) < P)
        Xs.append(Xg)
        labels += [g] * n
    D = sps.csr_matrix(np.vstack(Ds).astype(float))
    X = pd.DataFrame(np.vstack(Xs), columns=FEATS)
    e = gn.genre_embedding(D, X, np.array([f"w{i}" for i in range(V)]), pd.Series(labels), min_albums=100, min_df=30)
    raw = gn.cross_genre_agreement(e, "f0", corrected=False).iat[0, 1]
    cor = gn.cross_genre_agreement(e, "f0", corrected=True).iat[0, 1]
    assert cor > raw and 0.9 < cor < 1.1
    # f1 has no signal: corrected corr is undefined or noisy, raw near 0
    assert abs(gn.cross_genre_agreement(e, "f1", corrected=False).iat[0, 1]) < 0.3


def test_exclusive_labels():
    G = pd.DataFrame({"rock": [1, 1, 0, 0, 0], "rap": [0, 1, 1, 0, 0], "Unknown": [0, 0, 0, 1, 0]})
    prim = pd.Series(["rock", "rock", "rap", "Unknown", ""])
    assert gn.genre_labels(prim).isna().tolist() == [False, False, False, True, True]
    ex = gn.genre_labels(prim, G, "exclusive")
    assert ex.tolist()[0] == "rock" and pd.isna(ex[1]) and ex[2] == "rap" and pd.isna(ex[3]) and pd.isna(ex[4])


def test_neighbour_overlap_and_null_run():
    D, X, vocab, lab = make_data(seed=4, V=40, effect=0.5)
    e = gn.genre_embedding(D, X, vocab, lab, min_albums=100, min_df=30)
    jac, edge, chance = gn.neighbour_overlap(e, "rock", "rap", k=5)
    assert 0 <= edge <= 1 and 0 < chance < 1 and jac.between(0, 1).all()
    assert len(gn.nearest_in_genre(e, "w0", "rock", 5)) == 5
    null = gn.heterogeneity_null(D, X, vocab, lab, n_perm=2, min_albums=100, min_df=30)
    assert (null["heterogeneous pairs (het_q<alpha)"] <= 3).all()


def test_signal_share_and_power():
    D, X, vocab, lab = make_data(seed=5, V=40, effect=0.8)
    e = gn.genre_embedding(D, X, vocab, lab, min_albums=100, min_df=30)
    sh = gn.signal_share(e)
    assert sh.shape == (3, 3) and (sh.to_numpy() < 1).all()
    d = gn.detectable_effect(e)
    assert (d > 0).all() and len(d) == 3
    assert "median signal share" in gn.agreement_by_feature(e).columns
