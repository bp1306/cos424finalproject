import sys; sys.path.insert(0, sys.argv[1] + "/src")
import numpy as np
from pfspot import data, preprocess as pp, text, genre as gn
from pfspot.data import AUDIO_FEATURES as FEATURES
pf, sp = data.load_pitchfork(), data.load_spotify()
df, _ = pp.merge_sources(pf, sp, min_words=100)
X_rank = pp.standardize(df, FEATURES, method="rank")
dtm_all = text.build_doc_term(df["content"], min_df=100, max_df=0.5)
cap = text.capitalization_ratio(df["content"], dtm_all.vocab)
dtm = dtm_all.subset(~(cap.to_numpy() > 0.8))
G = data.genre_dummies(df["genres"])
lab = gn.genre_labels(df["primary_genre"], G, mode="primary")
GENRES = [g for g, n in lab.value_counts().items() if n >= 300]
emb = gn.genre_embedding(dtm.D, X_rank, dtm.vocab, lab, min_albums=300, min_df=30, genres=GENRES)
het = gn.heterogeneity(emb); mv = gn.multivariate_heterogeneity(emb)
for a in (0.0, 0.05):
    print(f"ALPHA={a}: heterogeneous pairs={int((het.het_q < a).sum())}, genre-dependent words={int((mv.q < a).sum())}, "
          f"sign flips={len(gn.sign_flips(het, emb, alpha=a))}, pooled-significant pairs={int((het.pooled_q < a).sum())}")
print("coverage:\n", emb.coverage())
