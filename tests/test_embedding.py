"""Check the vectorised z / SE against a naive per-word loop on random data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pfspot import embedding as em  # noqa: E402


def test_matches_naive():
    rng = np.random.default_rng(1)
    n, V, p = 300, 25, 4
    D = (rng.random((n, V)) < 0.3).astype(float)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=list("abcd"))
    emb = em.word_feature_embedding(sparse.csr_matrix(D), X, [f"w{i}" for i in range(V)])
    for w in range(V):
        m = D[:, w] == 1
        for j, f in enumerate(X.columns):
            x1, x0 = X[f][m], X[f][~m]
            z = x1.mean() - x0.mean()
            se = np.sqrt(x1.var(ddof=1) / len(x1) + x0.var(ddof=1) / len(x0))
            assert np.isclose(emb.z.iloc[w, j], z)
            assert np.isclose(emb.se.iloc[w, j], se)


def test_bh_fdr_monotone():
    p = np.array([0.001, 0.01, 0.02, 0.5, 0.04])
    q = em.bh_fdr(p)
    assert np.all(q >= p) and np.all(q <= 1)
    assert np.all(np.diff(q[np.argsort(p)]) >= -1e-12)
