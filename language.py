"""Compare musical word similarity with ordinary language similarity (proposal Section 4.4).

* language_vectors   embed each vocabulary word with a pretrained text-embedding model
                     (default Qwen3-Embedding-0.6B, as named in the proposal), cached to disk
* similarity_agreement_matrix
                     Spearman correlation between the word-word cosine similarities of several
                     embeddings over the same words (representational similarity analysis): do
                     the different representations reach the same conclusion?
* acoustic_synonyms  pairs that are close musically but far apart linguistically, using
                     percentile ranks of each similarity so the two scales are comparable
                     (the proposal's "normalise by the average pairwise distance")
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def language_vectors(words, model_name="Qwen/Qwen3-Embedding-0.6B", cache: Path | None = None,
                     batch_size=64) -> pd.DataFrame:
    words = list(words)
    if cache is not None and Path(cache).exists():
        E = pd.read_parquet(cache)
        if set(words) <= set(E.index):
            return E.loc[words]
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_name, device="cpu")
    V = m.encode(words, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    E = pd.DataFrame(V, index=words)
    E.columns = E.columns.astype(str)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        E.to_parquet(cache)
    return E


def _unit(E: pd.DataFrame) -> np.ndarray:
    A = E.to_numpy(float)
    return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)


def cosine_matrix(E: pd.DataFrame) -> np.ndarray:
    U = _unit(E)
    return U @ U.T


def similarity_agreement_matrix(embeddings: dict[str, pd.DataFrame], words, n_pairs=200_000, seed=0):
    """Spearman correlation of pairwise cosine similarities between every two embeddings,
    over a random sample of word pairs (all embeddings restricted to the same words)."""
    words = list(words)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(words), n_pairs)
    j = rng.integers(0, len(words), n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    sims = {}
    for name, E in embeddings.items():
        U = _unit(E.loc[words])
        sims[name] = (U[i] * U[j]).sum(1)
    names = list(sims)
    M = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            r = stats.spearmanr(sims[names[a]], sims[names[b]]).statistic
            M.iloc[a, b] = M.iloc[b, a] = r
    return M


def acoustic_synonyms(music: pd.DataFrame, lang: pd.DataFrame, words, music_pct=0.99, lang_pct=0.25,
                      top=40):
    """Pairs in the top (1 - music_pct) of musical similarity but the bottom lang_pct of language
    similarity. Percentiles are taken over all word pairs, so both similarities are on one scale."""
    words = list(words)
    Sm = cosine_matrix(music.loc[words])
    Sl = cosine_matrix(lang.loc[words])
    iu = np.triu_indices(len(words), 1)
    m, l = Sm[iu], Sl[iu]
    m_rank = stats.rankdata(m) / len(m)
    l_rank = stats.rankdata(l) / len(l)
    sel = (m_rank >= music_pct) & (l_rank <= lang_pct)
    out = pd.DataFrame({"word_a": np.array(words)[iu[0][sel]], "word_b": np.array(words)[iu[1][sel]],
                        "music_cos": m[sel], "music_pct": m_rank[sel], "language_cos": l[sel],
                        "language_pct": l_rank[sel]})
    out["gap"] = out.music_pct - out.language_pct
    return out.sort_values(["gap", "music_cos"], ascending=False).head(top).reset_index(drop=True)
