"""Checks for the graph embedding: graph construction, W^T A W, and PPMI."""
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pfspot import graph as gr  # noqa: E402


def test_knn_graph_symmetric_no_self_no_same_group():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    groups = np.repeat(np.arange(50), 4)          # 4 albums per "artist"
    A = gr.album_knn_graph(X, k=5, groups=groups)
    assert (A != A.T).nnz == 0                    # symmetric
    assert A.diagonal().sum() == 0                # no self-loops
    i, j = A.nonzero()
    assert np.all(groups[i] != groups[j])         # no same-artist edges
    assert np.asarray(A.sum(1)).min() >= 5        # every album keeps >= k neighbours


def test_word_graph_matches_definition():
    rng = np.random.default_rng(1)
    W = (rng.random((30, 6)) < 0.4).astype(float)
    A = (rng.random((30, 30)) < 0.2).astype(float)
    A = np.triu(A, 1); A = A + A.T
    M = gr.word_graph(sparse.csr_matrix(W), sparse.csr_matrix(A))
    brute = np.zeros((6, 6))
    for i in range(30):
        for j in range(30):
            brute += A[i, j] * np.outer(W[i], W[j])
    assert np.allclose(M, brute)


def test_ppmi_definition():
    M = np.array([[4.0, 1.0], [1.0, 2.0]])
    T, r = M.sum(), M.sum(1)
    expected = np.maximum(np.log(M * T / np.outer(r, r)), 0)
    assert np.allclose(gr.ppmi(M), expected, atol=1e-6)
