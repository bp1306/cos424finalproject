# What Critics' Words Say About Sound: Pitchfork Reviews × Spotify Audio Features

**COS 424 Final Project.** Noor Zeb, Darren Alexis, Grace Tan, Brian Phillips, Ark Bunyan.

Pitchfork reviews describe how albums sound, and Spotify's audio features measure it. We ask how the two relate. Do critics' words carry information about measured sound? Is that just genre? What does the space of critical vocabulary look like? And does music connect words that ordinary language keeps apart?

## Start here

| | |
|---|---|
| **[`final_analysis.ipynb`](final_analysis.ipynb)** | **The single main notebook.** Every result, figure, robustness check and interpretation, executed, with outputs. Also available as [`final_analysis.pdf`](final_analysis.pdf). |
| [`VERIFICATION.md`](VERIFICATION.md) | How every number in the notebook was checked, and how to check it again by hand. |

All implementation logic lives in the Python package `src/pfspot/` and in `scripts/`. The notebook only calls it and presents the results.

## Repository layout

```
final_analysis.ipynb     main notebook (executed); final_analysis.pdf is the same as a PDF
src/pfspot/              the analysis code (a Python package; see the table below)
scripts/                 slow computations whose results the notebook loads from data/processed/,
                         and the verification tools
tests/                   unit tests (python -m pytest tests)
appendix/                four supporting notebooks with more detail on individual methods
data/raw/                the two input files (not in git; see "Data")
data/processed/          cached results the main notebook loads (in git)
data/external/           word-similarity benchmarks and a WordNet adjective list, with sources
figures/                 figures written by the notebooks (figures/final/ for the main notebook)
verification/            reports of the automated checks (see VERIFICATION.md)
docs/planning/           planning notes from the project (not needed to run anything)
```

| module | what it does |
|---|---|
| `data.py` | loads the Pitchfork SQLite database and the Spotify CSV; normalises artist/album names for the join |
| `preprocess.py` | data-quality flags, the cleaning funnel, standardisation, genre residualisation |
| `text.py` | review text → binary word-presence matrix; proper-noun filter |
| `pipeline.py` | runs cleaning → vocabulary → word profiles in one call |
| `embedding.py` | word–feature profiles z, Welch tests, Benjamini–Hochberg FDR, shuffled-data null, split-half reliability, PCA |
| `genre.py`, `viz_genre.py` | within-genre profiles, cross-genre agreement, heterogeneity tests |
| `neighbors.py` | cosine nearest neighbours, neighbourhood overlap and stability |
| `graph.py` | graph embedding: album kNN graph → Wᵀ A W → PPMI → truncated SVD; dimension choice; word map; held-out prediction |
| `regularized.py` | nested cross-validation of ridge vs lasso / elastic net |
| `language.py` | language-model word vectors, benchmark scores, agreement matrix, Mantel test, acoustic-synonym search |
| `contrastive.py` | contrastive encoder (reviews ↔ audio), seeds and validation split, ridge baseline |
| `robustness.py` | uncertain-match check, leakage-free and chronological prediction, data anomalies |
| `report.py` | loads the cached results and builds summary tables for the notebook |
| `viz.py` | figures |

| supporting notebook (`appendix/`) | content |
|---|---|
| `analysis.ipynb` | our Milestone 2 notebook: data exploration, word–feature profiles and their checks |
| `analysis_genre_embedding.ipynb` | within-genre profiles and genre-heterogeneity tests |
| `analysis_graph_embedding.ipynb` | the graph embedding in depth: toy example, validation, word → album retrieval |
| `knn_analysis.ipynb` | which word neighbourhoods survive genre adjustment |
| `analysis_contrastive_encoder.ipynb` | contrastive text–audio feature alignment and album retrieval |

## Data

Put two files in `data/raw/` (they are not in the repository because of their size and licences):

| file | source |
|---|---|
| `pitchfork.db` | `pitchfork.db` at the root of [nolanbconaway/pitchfork-data](https://github.com/nolanbconaway/pitchfork-data) (84 MB; 18,393 reviews from 1999 to January 2017, with full text). The notebook downloads it if missing. (`scrape/scrape.results.db` in that repository is only a list of URLs and has no review text.) |
| `spotify_pitchfork.csv` | `output-data.csv` from [Zenodo record 3603330](https://zenodo.org/records/3603330) (P4KxSpotify), renamed. Expected MD5: `ef1de60923bc1ee13d946c6a05e54a0d`. |

## Reproducing the results

Tested with Python 3.13 on Linux; the exact versions are pinned in `requirements.txt`.

```bash
pip install -r requirements.txt
```

Run the main notebook (about 4 minutes). It uses the cached results in `data/processed/`:

```bash
jupyter nbconvert --to notebook --execute --inplace final_analysis.ipynb
```

Or open it interactively:

```bash
jupyter lab final_analysis.ipynb
```

Run the tests and the independent sanity checks (about 2 minutes):

```bash
python -m pytest -q tests
```

```bash
python scripts/sanity_checks.py
```

To recompute the cached results from scratch instead of loading them (about 2 hours on 4 CPU cores in total), see Section 2.4 of [`VERIFICATION.md`](VERIFICATION.md). The scripts are `run_regularized.py`, `run_robustness.py`, `run_contrastive.py` and `run_language.py`, plus re-executing `appendix/analysis_graph_embedding.ipynb`. `run_language.py` downloads two language models (about 2 GB).

## Key data decisions

* **About 1,600 Spotify rows are dropped** because their feature vector is identical to a different artist's album with the same title. The source matched some albums by title alone; for example, French Kicks' *Swimming* carries Mac Miller's *Swimming* features. Rows with `-1` (missing) codes are also dropped. 13,329 albums remain.
* **`key` is excluded,** because an album average of a categorical pitch class has no meaning.
* **Pitchfork's own genre tags are used,** not the CSV's `genre` column, which disagrees with them for about 22 % of albums.
* **The vocabulary is 5,943 words.** A word must appear in at least 100 and at most 50 % of reviews. Words capitalised more than 80 % of the time (mostly names) are removed.
