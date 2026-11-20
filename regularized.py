"""Ridge vs lasso vs elastic net for predicting audio features from review words.

Answers the Milestone 2 feedback question: which regularised regression is appropriate,
and which hyperparameters need tuning?

Design (every model sees exactly the same splits):
  * outer loop: 5 artist-grouped folds (graph.grouped_folds), so no artist is in both the
    training and the test part; R^2 is computed on the held-out fold only;
  * inner loop: 3 artist-grouped folds inside the training part, used only to choose the
    penalty strength (and, for elastic net, the L1/L2 mix); the chosen setting is then
    refitted on the whole training part;
  * one penalty per audio feature (features differ a lot in how much text signal they have).

Inputs are binary word indicators (the bag of words), not rescaled, so every word's
coefficient is "change in the feature (SD) when the word appears".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from .graph import grouped_folds


def _inner_splits(groups_tr, n_inner, seed):
    return list(grouped_folds(groups_tr, n_inner, seed))


def _ridge_svd_fit(Xc, Y, alphas):
    """Ridge coefficients for every alpha at once from one symmetric eigendecomposition.

    Uses the p x p Gram matrix X'X when there are more albums than words, otherwise the
    n x n kernel XX' (same solution, smaller matrix). Mathematically identical to the SVD form
    beta(a) = V diag(s / (s^2 + a)) U'Y."""
    n, p = Xc.shape
    out = {}
    if p <= n:
        lam, V = np.linalg.eigh(Xc.T @ Xc)            # X'X = V diag(lam) V'
        VtXtY = V.T @ (Xc.T @ Y)                      # (p, T)
        for a in alphas:
            out[a] = V @ (VtXtY / (lam + a)[:, None])
    else:
        lam, U = np.linalg.eigh(Xc @ Xc.T)            # XX' = U diag(lam) U'
        UtY = U.T @ Y
        for a in alphas:
            out[a] = Xc.T @ (U @ (UtY / (lam + a)[:, None]))
    return out


def ridge_nested(W, Y, groups, alphas=np.logspace(-1, 6, 15), n_outer=5, n_inner=3, seed=0):
    """Returns (scores, chosen) long tables. scores: fold, feature, r2. chosen: fold, feature, alpha."""
    W = np.asarray(W.todense() if sparse.issparse(W) else W, dtype=np.float64)
    T = Y.shape[1]
    rows, chosen = [], []
    for fold, (tr, te) in enumerate(grouped_folds(groups, n_outer, seed)):
        # inner CV error for every alpha and target
        err = np.zeros((len(alphas), T))
        for itr, ite in _inner_splits(groups[tr], n_inner, seed + 1):
            a_tr, a_te = tr[itr], tr[ite]
            mx, my = W[a_tr].mean(0), Y[a_tr].mean(0)
            B = _ridge_svd_fit(W[a_tr] - mx, Y[a_tr] - my, alphas)
            for k, a in enumerate(alphas):
                P = (W[a_te] - mx) @ B[a] + my
                err[k] += ((Y[a_te] - P) ** 2).sum(0)
        best = alphas[err.argmin(0)]                  # one alpha per target
        mx, my = W[tr].mean(0), Y[tr].mean(0)
        B = _ridge_svd_fit(W[tr] - mx, Y[tr] - my, np.unique(best))
        for t in range(T):
            P = (W[te] - mx) @ B[best[t]][:, t] + my[t]
            r2 = 1 - ((Y[te, t] - P) ** 2).sum() / ((Y[te, t] - Y[te, t].mean()) ** 2).sum()
            rows.append({"fold": fold, "target": t, "r2": r2})
            chosen.append({"fold": fold, "target": t, "alpha": best[t],
                           "at_grid_edge": best[t] in (alphas[0], alphas[-1])})
    return pd.DataFrame(rows), pd.DataFrame(chosen)


def enet_nested(W, Y, groups, l1_ratios=(1.0, 0.5, 0.1), n_alphas=15, eps=1e-2, n_outer=5, n_inner=3,
                seed=0, n_jobs=1):
    """Lasso (l1_ratio=1) and elastic net, tuned by inner grouped CV over the alpha path and l1_ratio.
    Returns (scores, chosen, coefs): coefs = per fold/target selected-word sets for stability analysis."""
    from joblib import Parallel, delayed
    from sklearn.linear_model import ElasticNetCV

    W = np.asarray(W.todense() if sparse.issparse(W) else W, dtype=np.float64)

    def one(fold, tr, te, t):
        cv = _inner_splits(groups[tr], n_inner, seed + 1)
        m = ElasticNetCV(l1_ratio=list(l1_ratios), alphas=n_alphas, eps=eps, cv=cv,
                         max_iter=3000, tol=1e-3, selection="random", random_state=seed)
        m.fit(W[tr], Y[tr, t])
        P = m.predict(W[te])
        r2 = 1 - ((Y[te, t] - P) ** 2).sum() / ((Y[te, t] - Y[te, t].mean()) ** 2).sum()
        nz = np.flatnonzero(m.coef_)
        return ({"fold": fold, "target": t, "r2": r2},
                {"fold": fold, "target": t, "alpha": m.alpha_, "l1_ratio": m.l1_ratio_, "n_nonzero": len(nz)},
                {"fold": fold, "target": t, "nonzero": nz})

    jobs = [(fold, tr, te, t) for fold, (tr, te) in enumerate(grouped_folds(groups, n_outer, seed))
            for t in range(Y.shape[1])]
    out = Parallel(n_jobs=n_jobs)(delayed(one)(*j) for j in jobs)
    return (pd.DataFrame([o[0] for o in out]), pd.DataFrame([o[1] for o in out]), [o[2] for o in out])


def selection_stability(coef_sets, n_targets):
    """Mean pairwise Jaccard overlap of the selected-word sets across outer folds, per target."""
    res = {}
    for t in range(n_targets):
        sets = [set(c["nonzero"]) for c in coef_sets if c["target"] == t]
        jac = [len(a & b) / max(len(a | b), 1) for i, a in enumerate(sets) for b in sets[i + 1:]]
        res[t] = float(np.mean(jac)) if jac else np.nan
    return pd.Series(res)
