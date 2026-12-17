# Re-execution check: `analysis_graph_embedding.ipynb`

Re-executed from raw data in 122 s. Code cells: 18. **Identical: 18; differ: 0; errors: 0.**

Text outputs are compared exactly after normalising whitespace and memory addresses. Figures are compared by count only (column 3: committed → re-run); check them by eye.

| cell | status | figures | first line of code |
|---|---|---|---|
| 2 | identical | 0 → 0 | `import sys` |
| 5 | identical | 0 → 0 | `res = pipeline.run()` |
| 7 | identical | 0 → 0 | `A = gr.album_knn_graph(X, k=10, groups=df["artist"])` |
| 9 | identical | 0 → 0 | `ex = df.index[(df.artist == "massive attack") & (df.title == "mezzanin` |
| 11 | identical | 0 → 0 | `M = gr.word_graph(W, A)` |
| 13 | identical | 0 → 0 | `coherence = pd.Series(gr.pmi_diagonal(M), index=vocab, name="sonic coh` |
| 16 | identical | 1 → 1 | `vecs_all, S = gr.svd_embedding(P, vocab, dim=60, seed=SEED)` |
| 18 | identical | 0 → 0 | `E = gr.drop_frequency_dim(vecs_all, DIM)            # graph embedding:` |
| 21 | identical | 0 → 0 | `queries = ["dreamy", "glacial", "aggressive", "abrasive", "lush", "spa` |
| 23 | identical | 1 → 1 | `from sklearn.linear_model import RidgeCV` |
| 25 | identical | 0 → 0 | `eval_words = z_emb.doc_freq[sig_words].nlargest(1500).index` |
| 26 | identical | 0 → 0 | `def variant(Xv, k=10, groups=df["artist"]):` |
| 28 | identical | 1 → 1 | `RECOMPUTE = False` |
| 31 | identical | 0 → 0 | `from sklearn.cluster import KMeans` |
| 33 | identical | 1 → 1 | `CLUSTER_NAMES = {0: 'atmospheric & drone', 1: 'guitar rock', 2: 'hip-h` |
| 36 | identical | 2 → 2 | `from sklearn.manifold import TSNE` |
| 39 | identical | 0 → 0 | `def albums_for(word, n=6):` |
| 42 | identical | 0 → 0 | `# save the word vectors and cluster assignments for later work` |

No differences.
