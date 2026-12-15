# Pitchfork reviews × Spotify audio features

Which words in Pitchfork album reviews carry information about how the album *sounds*, as measured by Spotify's audio features?

For every word $w$ and standardised audio feature $X_j$ we compute

$$z_{w,j} = \mathbb{E}[X_j \mid w \text{ appears}] - \mathbb{E}[X_j \mid w \text{ does not appear}]$$

This gives each word a 9-dimensional profile. We test it (FDR, shuffled-data null, split-half reliability), predict held-out albums' sound from review text, separate genre from description, build a graph embedding of the vocabulary, and compare musical with linguistic word similarity.

**Start here → [`final_analysis.ipynb`](final_analysis.ipynb)**. This is the single main notebook, with all outputs. All implementation logic lives in `src/pfspot/`.

**Checking the results → [`VERIFICATION.md`](VERIFICATION.md)**. Every appendix notebook has been re-executed from the raw data and matches its committed output, and the core results have been recomputed independently (`verification/`). The guide lists every headline number with where it comes from and how to check it by hand.

**Contributions → [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md)**.

The five appendix notebooks go into more detail on individual methods:

| notebook | content |
|---|---|
| `analysis.ipynb` | data exploration, word–feature profiles and their checks |
| `analysis_genre_embedding.ipynb` | within-genre profiles, cross-genre agreement, heterogeneity tests |
| `analysis_graph_embedding.ipynb` | graph embedding (album kNN graph → Wᵀ A W → PPMI → SVD), validation, clusters |
| `analysis_contrastive_encoder.ipynb` | CLIP-style contrastive encoder, original single-seed run (needs `torch`) |
| `knn_analysis.ipynb` | which word neighbourhoods survive genre adjustment |

## Repository layout

```
final_analysis.ipynb      main notebook (research question, four sub-questions, robustness, conclusions)
analysis*.ipynb           appendix notebooks (see above)
src/pfspot/
  data.py                 loaders for the Pitchfork SQLite DB + Spotify CSV; join-key normalisation
  preprocess.py           data-quality flags, merge/cleaning funnel, standardisation, genre residualisation
  text.py                 binary document-term matrix, proper-noun (capitalisation) filter
  embedding.py            z_{w,j}, Welch SE, BH-FDR, permutation null, split-half reliability, PCA, neighbours
  genre.py, viz_genre.py  within-genre profiles, agreement, heterogeneity (Cochran's Q / I²)
  graph.py                album kNN graph, word graph W^T A W, PPMI, truncated SVD, stability, held-out prediction
  regularized.py          nested ridge vs lasso / elastic net
  language.py             language-model word vectors, method-agreement matrix, acoustic-synonym search
  robustness.py           uncertain-match check, leakage-free held-out prediction, chronological split
  report.py               loads cached results and builds summary tables for final_analysis.ipynb
  contrastive.py          contrastive encoder: validation split, refit, several seeds, ridge baseline
  neighbors.py            cosine neighbourhoods, overlap and stability (knn_analysis)
  viz.py                  figures
  pipeline.py             end-to-end pipeline
scripts/                  slow computations cached to data/processed/ (run_regularized, run_robustness, run_contrastive, run_language),
                          verification tools (verify_notebook.py, sanity_checks.py) and build_final_notebook.py
verification/             reports of the automated checks (see VERIFICATION.md)
data/external/            word-similarity benchmarks and the WordNet adjective list, with sources
tests/                    estimator, graph, genre and robustness tests
figures/                  PNGs written by the notebooks (figures/final/ for the main notebook)
data/raw/                 (git-ignored) raw inputs, see below
data/processed/           cached results used by the notebooks
```

## Data

Put two files in `data/raw/`:

| file | source |
|---|---|
| `pitchfork.db` | `pitchfork.db` at the root of [nolanbconaway/pitchfork-data](https://github.com/nolanbconaway/pitchfork-data) (~84 MB; 18,393 reviews 1999–2017 with full text). The notebook downloads it automatically if missing. Note: `scrape/scrape.results.db` in that repo is only the scraper's URL log and has **no review text**. |
| `spotify_pitchfork.csv` | [Zenodo record 3603330](https://zenodo.org/records/3603330): Pitchfork reviews 1999–2019 with album-averaged Spotify audio features. Download the CSV and rename it. |

## Running

```bash
pip install -r requirements.txt
```

```bash
jupyter lab analysis.ipynb
```

Or run headless (~35 s for `analysis.ipynb`; the graph notebook takes a few minutes, plus ~15 min the first time for the cached held-out evaluation):

```bash
jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
```

Pipeline only (writes `data/processed/*.csv`):

```bash
python scripts/run_pipeline.py --download
```

Run the tests:

```bash
python -m pytest -q tests
```

## Key preprocessing decisions

* **Dropped ~1,600 Spotify rows whose feature vector is shared by different artists.** The source matched some albums by title only, e.g. French Kicks' *Swimming* has Mac Miller's features. Also dropped rows with `-1` (missing) sentinels.
* Excluded `key` (album-average of a categorical pitch class has no meaning).
* Used Pitchfork's genre tags, not the CSV's `genre` column, which disagrees for ~22 % of albums.
* Words must appear in ≥ 100 reviews and ≤ 50 % of reviews. Words capitalised > 80 % of the time (artist/place names) are removed.
* Features are z-scored across albums. A rank-normal version is used as a robustness check.

The notebook (§9) has the findings, limitations and next steps.
