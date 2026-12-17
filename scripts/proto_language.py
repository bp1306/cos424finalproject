import sys; sys.path.insert(0, sys.argv[1] + "/src")
import numpy as np, pandas as pd
from pfspot import data, language as lg, viz
P = data.PROCESSED_DIR
def wide(f, v="z"): d = pd.read_csv(P / f); return d.pivot(index="word", columns="feature", values=v)
z, q, zr = wide("word_feature_embedding.csv"), wide("word_feature_embedding.csv", "q"), wide("word_feature_embedding_genre_resid.csv")
df = pd.read_csv(P / "word_feature_embedding.csv").groupby("word").doc_freq.first()
g = pd.read_csv(P / "graph_word_embedding.csv", index_col=0)
G = g[[c for c in g.columns if c not in ("cluster", "sonic_coherence")]]
L = lg.language_vectors(z.index, cache=P / "language_qwen3.parquet")
sig = q.index[(q < 0.05).any(axis=1)]
words = sorted(set(sig) & set(G.index) & set(L.index))
print(f"{len(words)} words with a significant profile")
embs = {"z-profile": z, "z-profile (genre-adjusted)": zr, "graph embedding": G, "language (Qwen3)": L}
M = lg.similarity_agreement_matrix(embs, words)
print("\nSpearman correlation of word-word cosine similarities (200k random pairs):"); print(M.round(3).to_string())
# null: shuffle word labels of language embedding -> correlation should be ~0
Ls = L.copy(); Ls.index = np.random.default_rng(0).permutation(L.index)
print("language (shuffled labels) vs graph:", round(lg.similarity_agreement_matrix({"a": G, "b": Ls}, words).iloc[0, 1], 3))
# stable words only for the synonym search (frequent enough that their vectors are reliable)
stable = [w for w in words if df[w] >= 200]
syn = lg.acoustic_synonyms(G, L, stable, music_pct=0.995, lang_pct=0.10, top=30)
print(f"\nCandidate acoustic synonyms among {len(stable)} words used in >=200 reviews (graph top 0.5%, language bottom 10%):")
print(syn.assign(word_a=syn.word_a.map(viz.censor), word_b=syn.word_b.map(viz.censor)).round(3).to_string())
# the converse: linguistic near-synonyms that critics use about different music
Sm, Sl = lg.cosine_matrix(G.loc[stable]), lg.cosine_matrix(L.loc[stable])
iu = np.triu_indices(len(stable), 1); from scipy import stats
mr, lr = stats.rankdata(Sm[iu]) / len(iu[0]), stats.rankdata(Sl[iu]) / len(iu[0])
sel = np.argsort(-(lr - mr))[:20]
print("\nLinguistically close, musically far (language top, graph bottom):")
print(pd.DataFrame({"a": np.array(stable)[iu[0][sel]], "b": np.array(stable)[iu[1][sel]], "lang_pct": lr[sel].round(3), "music_pct": mr[sel].round(3)}).to_string())
