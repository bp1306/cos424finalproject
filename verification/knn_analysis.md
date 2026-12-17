# Re-execution check: `knn_analysis.ipynb`

Re-executed from raw data in 13 s. Code cells: 6. **Identical: 6; differ: 0; errors: 0.**

Text outputs are compared exactly after normalising whitespace and memory addresses. Figures are compared by count only (column 3: committed → re-run); check them by eye.

| cell | status | figures | first line of code |
|---|---|---|---|
| 1 | identical | 0 → 0 | `import sys` |
| 3 | identical | 1 → 1 | `raw_neighbors, adjusted_neighbors = neighbors.compare_embeddings(raw, ` |
| 4 | identical | 0 → 0 | `anchors = ["glacial", "abrasive", "lush", "funky", "dreamy", "banter",` |
| 6 | identical | 0 → 0 | `artist = result.df["artist"].map(data.normalize_key)` |
| 7 | identical | 0 → 0 | `group_queries = [word for word in queries if word in split_words]` |
| 9 | identical | 1 → 1 | `examples_to_plot = ["banter", "concert", "audience", "performance", "f` |

No differences.
