# Pitchfork reviews × Spotify audio features

Which words in Pitchfork album reviews carry information about how the album *sounds*, as measured by Spotify's audio features?

For every word $w$ and standardised audio feature $X_j$ we compute

$$z_{w,j} = \mathbb{E}[X_j \mid w \text{ appears}] - \mathbb{E}[X_j \mid w \text{ does not appear}]$$

This gives each word a 9-dimensional "feature-discrimination" vector. We then test it (FDR, permutation null, split-half reliability), study its geometry (PCA, nearest neighbours), and separate genre from description (genre-residualised features).

**Start here → [`analysis.ipynb`](analysis.ipynb)**. This is the main notebook, committed with all outputs. All implementation logic lives in `src/pfspot/`. The notebook only calls it.

## Repository layout

```
analysis.ipynb            main notebook: descriptive stats, preprocessing, EDA, embedding, findings
src/pfspot/
  data.py                 loaders for the Pitchfork SQLite DB + Spotify CSV; join-key normalisation
  preprocess.py           data-quality flags, merge/cleaning funnel, standardisation, genre residualisation
  text.py                 binary document-term matrix, proper-noun (capitalisation) filter
  embedding.py            z_{w,j}, Welch SE, BH-FDR, permutation null, split-half reliability, PCA, neighbours
  viz.py                  all figures
  pipeline.py             end-to-end pipeline (used by scripts/run_pipeline.py)
scripts/run_pipeline.py   CLI: runs everything and writes CSVs to data/processed/
tests/                    correctness test of the vectorised estimator vs a naive loop
figures/                  PNGs written by the notebook
data/raw/                 (git-ignored) raw inputs, see below
data/processed/           (git-ignored) outputs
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

Or run headless (~35 s):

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
