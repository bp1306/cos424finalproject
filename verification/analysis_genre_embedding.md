# Re-execution check: `analysis_genre_embedding.ipynb`

Re-executed from raw data in 19 s. Code cells: 22. **Identical: 22; differ: 0; errors: 0.**

Text outputs are compared exactly after normalising whitespace and memory addresses. Figures are compared by count only (column 3: committed → re-run); check them by eye.

| cell | status | figures | first line of code |
|---|---|---|---|
| 2 | identical | 0 → 0 | `import sys` |
| 4 | identical | 0 → 0 | `data.PITCHFORK_DB.parent.mkdir(parents=True, exist_ok=True)` |
| 6 | identical | 0 → 0 | `lab = gn.genre_labels(df["primary_genre"], G, mode="primary")` |
| 8 | identical | 0 → 0 | `emb_g = gn.genre_embedding(dtm.D, X_rank, dtm.vocab, lab, min_albums=M` |
| 10 | identical | 0 → 0 | `null = gn.heterogeneity_null(dtm.D, X_rank, dtm.vocab, lab, n_perm=5, ` |
| 12 | identical | 1 → 1 | `probe = ["dark", "heavy", "warm", "bright", "dreamy", "aggressive", "g` |
| 14 | identical | 2 → 2 | `agree_raw = gn.cross_genre_agreement(emb_g, corrected=False)` |
| 16 | identical | 1 → 1 | `by_feat = gn.agreement_by_feature(emb_g, corrected=True)` |
| 18 | identical | 0 → 0 | `het = gn.heterogeneity(emb_g)` |
| 20 | identical | 0 → 0 | `cols = ["word", "feature", "n_genres", "pooled_z", "I2", "het_q", "gen` |
| 22 | identical | 3 → 3 | `for f in ["valence", "energy", "danceability"]:` |
| 24 | identical | 1 → 1 | `f = "valence"` |
| 26 | identical | 0 → 0 | `flips = gn.sign_flips(het, emb_g, alpha=ALPHA)` |
| 28 | identical | 0 → 0 | `mv = gn.multivariate_heterogeneity(emb_g)` |
| 30 | identical | 0 → 0 | `pairs = [("folk", "acousticness"), ("folk", "energy"), ("instrumental"` |
| 32 | identical | 0 → 0 | `pooled = gn.pooled_embedding(het)` |
| 34 | identical | 1 → 1 | `contrast = ["instrumental", "folk", "pop", "piano", "classical", "ethe` |
| 36 | identical | 0 → 0 | `sig_words = het.loc[het.pooled_q < ALPHA, "word"].unique()` |
| 38 | identical | 1 → 1 | `ov = gn.neighbour_overlap_matrix(emb_g, k=10, words=sig_words)` |
| 40 | identical | 0 → 0 | `X_rank_res = pp.residualize(X_rank, G)` |
| 42 | identical | 0 → 0 | `def summarise(e, name):` |
| 44 | identical | 0 → 0 | `out = data.PROCESSED_DIR` |

No differences.
