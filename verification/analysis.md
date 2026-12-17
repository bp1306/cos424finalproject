# Re-execution check: `analysis.ipynb`

Re-executed from raw data in 35 s. Code cells: 28. **Identical: 28; differ: 0; errors: 0.**

Text outputs are compared exactly after normalising whitespace and memory addresses. Figures are compared by count only (column 3: committed → re-run); check them by eye.

| cell | status | figures | first line of code |
|---|---|---|---|
| 1 | identical | 0 → 0 | `import sys` |
| 3 | identical | 0 → 0 | `if not data.PITCHFORK_DB.exists():` |
| 5 | identical | 0 → 0 | `display(pf[["artist", "title", "score", "best_new_music", "author", "p` |
| 8 | identical | 0 → 0 | `display(sp[["artist", "album", "score", "releaseyear", "genre"] + FEAT` |
| 11 | identical | 0 → 0 | `spf = pp.flag_spotify_quality(sp)` |
| 14 | identical | 0 → 0 | `df, report = pp.merge_sources(pf, sp, min_words=100)` |
| 16 | identical | 0 → 0 | `display(pd.crosstab(df.primary_genre, df.spotify_csv_genre.fillna("(no` |
| 19 | identical | 0 → 0 | `X = pp.standardize(df, FEATURES, method="zscore")` |
| 21 | identical | 1 → 1 | `dtm_all = text.build_doc_term(df["content"], min_df=100, max_df=0.5)` |
| 24 | identical | 3 → 3 | `viz.plot_score_distribution(df["score"], path=FIG / "scores.png");` |
| 27 | identical | 2 → 2 | `viz.plot_feature_distributions(df, FEATURES, path=FIG / "feature_distr` |
| 30 | identical | 1 → 1 | `# mean standardised feature value for albums carrying each genre tag` |
| 33 | identical | 1 → 1 | `rho = df[FEATURES].corrwith(df["score"], method="spearman")` |
| 36 | identical | 0 → 0 | `emb = em.word_feature_embedding(dtm.D, X, dtm.vocab)` |
| 38 | identical | 1 → 1 | `probe = ["acoustic", "folk", "banjo", "piano", "ambient", "drone", "in` |
| 40 | identical | 1 → 1 | `viz.plot_top_words(emb, FEATURES, k=10, path=FIG / "top_words_raw.png"` |
| 42 | identical | 1 → 1 | `viz.plot_volcano(emb, "valence", path=FIG / "volcano_valence.png");` |
| 45 | identical | 0 → 0 | `null_z = em.permutation_null(dtm.D, X, dtm.vocab, n_perm=5, seed=SEED)` |
| 48 | identical | 1 → 1 | `rel = pd.concat([` |
| 51 | identical | 0 → 0 | `norm = pd.Series(np.linalg.norm(emb.z, axis=1), index=emb.z.index, nam` |
| 53 | identical | 0 → 0 | `emb_rank = em.word_feature_embedding(dtm.D, X_rank, dtm.vocab)` |
| 56 | identical | 1 → 1 | `Zs = emb.z[sig.any(axis=1)]` |
| 58 | identical | 0 → 0 | `queries = ["dreamy", "aggressive", "melancholy", "lush", "abrasive", "` |
| 61 | identical | 0 → 0 | `X_res = pp.residualize(X, G)` |
| 62 | identical | 1 → 1 | `viz.plot_top_words(emb_res, FEATURES, k=10, path=FIG / "top_words_genr` |
| 64 | identical | 1 → 1 | `viz.plot_raw_vs_residual(emb.z["speechiness"], emb_res.z["speechiness"` |
| 66 | identical | 0 → 0 | `drop = pd.Series(np.linalg.norm(emb.z, axis=1) - np.linalg.norm(emb_re` |
| 67 | identical | 0 → 0 | `# save the cleaned data and both embeddings for later stages of the pr` |

No differences.
