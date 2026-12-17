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


# --------------------------------------------------------------------------- #
# Language comparison v2: choosing the input format, a second (static) model,
# a Mantel test, and acoustic synonyms that two musical methods agree on
# --------------------------------------------------------------------------- #
from pathlib import Path as _Path

EXTERNAL = _Path(__file__).resolve().parents[2] / "data" / "external"

#: Ways of presenting a single word to Qwen3-Embedding. Qwen3 expects retrieval *queries* to carry an
#: instruction ("Instruct: ...\nQuery: ..."); documents are embedded bare.
QWEN_FORMATS = {
    "bare word": "{w}",
    "template": 'the word "{w}"',
    "instruction": "Instruct: Represent the everyday meaning of this English word\nQuery: {w}",
}


def load_benchmarks() -> dict[str, pd.DataFrame]:
    """SimLex-999 (similarity) and WordSim-353 (relatedness) as (w1, w2, human) tables, lower-cased."""
    sl = pd.read_csv(EXTERNAL / "SimLex-999.txt", sep="\t")[["word1", "word2", "SimLex999"]]
    sl.columns = ["w1", "w2", "human"]
    ws = pd.read_csv(EXTERNAL / "wordsim353.tsv", sep="\t", comment="#", header=None, names=["w1", "w2", "human"])
    return {name: t.assign(w1=t.w1.str.lower(), w2=t.w2.str.lower()) for name, t in
            {"SimLex-999": sl, "WordSim-353": ws}.items()}


def encode_qwen(words, fmt: str = "bare word", model=None, batch_size: int = 64) -> pd.DataFrame:
    """Embed words with Qwen3-Embedding-0.6B using one of QWEN_FORMATS (unit-length vectors)."""
    from sentence_transformers import SentenceTransformer
    if model is None:
        import torch
        model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cpu", model_kwargs={"dtype": torch.float32})
    m = model
    words = list(words)
    texts = [QWEN_FORMATS[fmt].format(w=w) for w in words]
    V = m.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    E = pd.DataFrame(V, index=words)
    E.columns = E.columns.astype(str)
    return E


def glove_vectors(words, model=None) -> pd.DataFrame:
    """GloVe 6B 300-d static word vectors (sentence-transformers packaging). Words GloVe does not know are dropped."""
    from sentence_transformers import SentenceTransformer
    m = model or SentenceTransformer("sentence-transformers/average_word_embeddings_glove.6B.300d", device="cpu")
    words = list(words)
    V = m.encode(words, batch_size=256, show_progress_bar=False)
    E = pd.DataFrame(V, index=words)
    E.columns = E.columns.astype(str)
    return E[np.linalg.norm(E.to_numpy(), axis=1) > 0]


def benchmark_scores(embed: dict[str, pd.DataFrame], benchmarks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Spearman correlation between cosine similarity and human ratings, per embedding and benchmark.

    Pairs with a word the embedding does not cover are skipped (coverage is reported)."""
    rows = []
    for ename, E in embed.items():
        U = pd.DataFrame(_unit(E), index=E.index)
        for bname, b in benchmarks.items():
            ok = b.w1.isin(U.index) & b.w2.isin(U.index)
            cos = (U.loc[b.w1[ok]].to_numpy() * U.loc[b.w2[ok]].to_numpy()).sum(1)
            rows.append({"embedding": ename, "benchmark": bname, "spearman": stats.spearmanr(cos, b.human[ok]).statistic,
                         "pairs covered": int(ok.sum()), "pairs": len(b)})
    return pd.DataFrame(rows)


def mantel_test(E1: pd.DataFrame, E2: pd.DataFrame, words, n_pairs: int = 200_000, n_perm: int = 999, seed: int = 0):
    """Mantel test: is the agreement between two embeddings' word-word similarities above chance?

    The statistic is the Spearman correlation of cosine similarities over a fixed random sample of word pairs.
    The null shuffles the word labels of E2 (a permutation of rows and columns of its similarity matrix,
    which keeps that matrix's internal structure). Returns (statistic, permutation p-value, null mean, null sd).
    """
    words = list(words)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(words), n_pairs)
    j = rng.integers(0, len(words), n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    S1 = cosine_matrix(E1.loc[words]).astype(np.float32)      # full matrices once; each shuffle is then a lookup
    S2 = cosine_matrix(E2.loc[words]).astype(np.float32)
    r1 = stats.rankdata(S1[i, j])

    def rho(perm):
        return np.corrcoef(r1, stats.rankdata(S2[perm[i], perm[j]]))[0, 1]

    obs = rho(np.arange(len(words)))
    null = np.array([rho(rng.permutation(len(words))) for _ in range(n_perm)])
    p = (1 + (np.abs(null) >= abs(obs)).sum()) / (n_perm + 1)
    return float(obs), float(p), float(null.mean()), float(null.std())


def acoustic_synonyms_v2(graph: pd.DataFrame, profile: pd.DataFrame, langs: dict[str, pd.DataFrame], words,
                         music_pct: float = 0.995, profile_pct: float = 0.95, lang_pct: float = 0.25,
                         per_word: int = 2, top: int = 20) -> pd.DataFrame:
    """Word pairs that are musically close but linguistically far.

    Musically close = top (1 - music_pct) of graph-embedding similarity AND top (1 - profile_pct) of
    z-profile similarity (two independently built musical representations must agree).
    Linguistically far = bottom lang_pct of similarity in EVERY language model given.
    All thresholds are percentiles over all pairs of ``words``, so the scales are comparable.
    Each word appears in at most ``per_word`` pairs, so one dense region cannot fill the list.
    Ranked by the mean musical percentile minus the mean language percentile.
    """
    words = list(words)
    iu = np.triu_indices(len(words), 1)
    def pct(E):
        s = cosine_matrix(E.loc[words])[iu]
        return stats.rankdata(s) / len(s), s
    g_p, g_s = pct(graph)
    z_p, z_s = pct(profile)
    sel = (g_p >= music_pct) & (z_p >= profile_pct)
    lang_p = {}
    for name, E in langs.items():
        lp, ls = pct(E)
        lang_p[name] = (lp, ls)
        sel &= lp <= lang_pct
    idx = np.where(sel)[0]
    out = pd.DataFrame({"word_a": np.array(words)[iu[0][idx]], "word_b": np.array(words)[iu[1][idx]],
                        "graph_pct": g_p[idx], "profile_pct": z_p[idx]})
    for name, (lp, _) in lang_p.items():
        out[f"{name}_pct"] = lp[idx]
    lang_mean = np.mean([lp[idx] for lp, _ in lang_p.values()], axis=0)
    out["gap"] = (out.graph_pct + out.profile_pct) / 2 - lang_mean
    out = out.sort_values("gap", ascending=False)
    used, keep = {}, []
    for r in out.itertuples():
        if used.get(r.word_a, 0) < per_word and used.get(r.word_b, 0) < per_word:
            keep.append(r.Index)
            used[r.word_a] = used.get(r.word_a, 0) + 1
            used[r.word_b] = used.get(r.word_b, 0) + 1
    return out.loc[keep].head(top).reset_index(drop=True)


def agreement_with_encoder(embs: dict, encoder_seeds: dict, words, name: str = "contrastive encoder (mean of 5 seeds)",
                           seed: int = 0):
    """Agreement matrix of ``embs`` plus one row/column for an encoder trained with several seeds.

    The encoder's agreement with each representation is averaged over its seeds. Also returns the mean
    agreement between pairs of seeds (how stable the encoder's word vectors are).
    """
    agree = similarity_agreement_matrix(embs, words, seed=seed)
    rows = pd.concat([similarity_agreement_matrix({**embs, "_enc": V}, words, seed=seed).loc["_enc"]
                      for V in encoder_seeds.values()], axis=1).mean(axis=1).drop("_enc")
    agree.loc[name] = rows
    agree[name] = agree.loc[name]
    agree.loc[name, name] = 1.0
    keys = list(encoder_seeds)
    seed_to_seed = float(np.mean([similarity_agreement_matrix({"a": encoder_seeds[a], "b": encoder_seeds[b]}, words).iloc[0, 1]
                                  for i, a in enumerate(keys) for b in keys[i + 1:]]))
    return agree, seed_to_seed


def mantel_table(embs: dict, pairs, words, n_perm: int = 999, seed: int = 0) -> pd.DataFrame:
    """Mantel test for each (name_a, name_b) pair of embeddings."""
    rows = []
    for a, b in pairs:
        rho, p, m, s = mantel_test(embs[a], embs[b], words, n_perm=n_perm, seed=seed)
        rows.append({"pair": f"{a} vs {b}", "ρ": rho, f"p ({n_perm} shuffles)": p, "null mean": m, "null sd": s})
    return pd.DataFrame(rows).set_index("pair")
