"""Checks for the helper functions final_analysis.ipynb calls (cluster/map, agreement with an encoder, neighbours)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pfspot import contrastive as ce, graph as gr, language as lg  # noqa: E402


def _vectors(n=60, d=5, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=(n, d)), index=[f"w{i}" for i in range(n)])


def test_cluster_words_labels_and_centre_similarity():
    U = gr.unit_rows(_vectors())
    labels, sim = gr.cluster_words(U, n_clusters=4, seed=0)
    assert set(labels.unique()) == {0, 1, 2, 3}
    assert sim.between(-1 - 1e-9, 1 + 1e-9).all()


def test_tsne_map_shape():
    xy = gr.tsne_map(gr.unit_rows(_vectors()), seed=0, perplexity=10)
    assert xy.shape == (60, 2) and list(xy.columns) == ["x", "y"]


def test_agreement_with_encoder_matrix_properties():
    words = [f"w{i}" for i in range(60)]
    embs = {"a": _vectors(seed=1), "b": _vectors(seed=2)}
    enc = {0: _vectors(seed=3), 1: _vectors(seed=3)}         # two identical "seeds"
    agree, s2s = lg.agreement_with_encoder(embs, enc, words, name="enc")
    assert np.allclose(np.diag(agree), 1)
    assert np.allclose(agree, agree.T)
    assert abs(s2s - 1) < 1e-9                                # identical seeds agree perfectly


def test_encoder_nearest_words_excludes_itself_and_ranks_by_cosine():
    V = pd.DataFrame([[1, 0], [0.9, 0.1], [0, 1], [-1, 0]], index=["a", "b", "c", "d"], dtype=float)
    assert ce.nearest_words(V, "a", 2) == ["b", "c"]


def test_description_vs_correlation_with_stub_encoder():
    from pfspot import feature_text as ft

    class Stub:                                    # deterministic stand-in for the sentence encoder
        def encode(self, texts, normalize_embeddings=True):
            v = np.array([[len(t), t.count("a") + 1.0, 1.0] for t in texts])
            return v / np.linalg.norm(v, axis=1, keepdims=True)

    rng = np.random.default_rng(0)
    feats = ["a1", "b2", "c3", "d4"]
    df = pd.DataFrame(rng.normal(size=(50, 4)), columns=feats)
    desc = {"set": {"a1": "aaa", "b2": "ab", "c3": "bbbbbb", "d4": "a"}}
    pairs, summ = ft.description_vs_correlation(df, feats, desc, model=Stub())
    assert len(pairs) == 6 and set(summ["compared with"]) == {"signed r", "|r|"}
    assert np.isclose(pairs.loc[pairs.pair == "a1 – b2", "pearson_r"].iloc[0], df.a1.corr(df.b2))
    assert pairs.cosine.between(-1, 1).all()
