# How to verify the analysis

This guide lets any group member check every result in `final_analysis.ipynb`, either by re-running the automated checks or by hand. Section 1 is the status as of the last full verification. Section 2 says how to repeat it. Section 3 lists each headline number with where it comes from and how to check it by hand. Section 4 lists the known anomalies and judgement calls.

---

## 1. Status of the last full verification

Everything was re-run from the raw data on a fresh machine (Python 3.13, pandas 3.0, scikit-learn 1.10, torch 2.15 CPU).

| what | how it was checked | result | report |
|---|---|---|---|
| `appendix/analysis.ipynb` (the Milestone 2 notebook) | re-executed from raw data, every code cell's output compared with the committed output | **28 / 28 cells identical** | `verification/analysis.md` |
| `appendix/analysis_genre_embedding.ipynb` | same | **22 / 22 identical** | `verification/analysis_genre_embedding.md` |
| `appendix/analysis_graph_embedding.ipynb` | same; its held-out prediction was recomputed from scratch (25 min) | **18 / 18 identical** | `verification/analysis_graph_embedding.md` |
| `appendix/analysis_contrastive_encoder.ipynb` (original contrastive encoder; reproduced and extended in Section 6) | re-executed from `appendix/`, every code cell compared with the committed output; separately, `contrastive.train_original` reproduces its training losses, retrieval scores and word vectors exactly in Section 6.1 | **30 / 30 identical** | `verification/analysis_contrastive_encoder.md` |
| `appendix/knn_analysis.ipynb` | same | **6 / 6 identical** | `verification/knn_analysis.md` |
| Core pipeline | recomputed with separate, plain code (sqlite3, pandas, scipy), compared with `pfspot` | **15 / 16 pass, 1 documented warning** (Section 4) | `verification/sanity_checks.md` |
| Cached results (`data/processed/`) | deleted and recomputed by their scripts | identical to the previous run where one existed (held-out R², ridge vs lasso, robustness) | — |
| `final_analysis.ipynb` (main notebook) | executed top to bottom in a **fresh clone of the repository** with only the two raw data files added, and every code cell's output compared with the committed notebook | **22 / 22 code cells identical**, no errors or warnings | — |
| Unit tests | `python -m pytest tests` | **25 / 25 pass** | — |
| Spotify data file | MD5 compared with the checksum Zenodo publishes | match (`ef1de609…a0d`) | — |

"Identical" means the printed text and tables are character-for-character the same after removing local file paths. Figures are checked by count only, because their bytes change with library versions. Look at them by eye.

---

## 2. How to repeat the verification

### 2.1 Set up

```bash
pip install -r requirements.txt
```

Put the two data files in `data/raw/` (see `README.md`):
- `pitchfork.db` from github.com/nolanbconaway/pitchfork-data, repo root, 84 MB;
- `spotify_pitchfork.csv`, which is `output-data.csv` from Zenodo record 3603330.

Check the Spotify file (expected MD5 `ef1de60923bc1ee13d946c6a05e54a0d`):

```bash
md5sum data/raw/spotify_pitchfork.csv
```

### 2.2 Fast checks (about 2 minutes)

```bash
python -m pytest -q tests
```

```bash
python scripts/sanity_checks.py
```

`sanity_checks.py` writes `verification/sanity_checks.md`. Every line should read PASS, plus the one known WARN described in Section 4.

### 2.3 Re-execute a notebook and compare it with its committed output

```bash
python scripts/verify_notebook.py appendix/analysis.ipynb --keep
```

The committed notebook is never modified. The report in `verification/<name>.md` lists every code cell as identical, differs (showing both versions) or error. Run times: `analysis` 30 s, `analysis_genre_embedding` 20 s, `knn_analysis` 15 s, `analysis_contrastive_encoder` 9 min, `analysis_graph_embedding` 25 min.

### 2.4 Recompute the cached results from scratch

`final_analysis.ipynb` loads six slow results from `data/processed/`. To recompute them, delete the files and run:

| cache | command | time (4 CPU cores) |
|---|---|---|
| `graph_heldout_prediction.csv` | run `appendix/analysis_graph_embedding.ipynb` (it rebuilds the file when it is missing) | 25 min |
| `regularized_*.csv` | `python scripts/run_regularized.py` | 40–70 min |
| `robust_*.csv` | `python scripts/run_robustness.py` | 20–40 min |
| `contrastive_*.csv`, `contrastive_word_vectors.parquet` | `python scripts/run_contrastive.py` | 1 min |
| `language_*.csv`, `language_*.parquet` | `python scripts/run_language.py` (downloads Qwen3 and GloVe, about 2 GB) | 12 min |

Then execute the main notebook (about 4 minutes):

```bash
jupyter nbconvert --to notebook --execute --inplace final_analysis.ipynb
```

---

## 3. Headline numbers: where each comes from and how to check it by hand

"§" refers to the section of `final_analysis.ipynb`. The hand checks use the cleaned sample, which `python scripts/run_pipeline.py` writes to `data/processed/albums_clean.csv` (one row per album, with the nine features).

### Data (§1)

| claim | value | produced by | check by hand |
|---|---|---|---|
| Pitchfork reviews | 18,389 distinct review IDs (18,393 rows) | `data.load_pitchfork` | Open `pitchfork.db` in any SQLite viewer: `select count(distinct reviewid) from reviews` |
| Spotify rows | 18,403 | `data.load_spotify` | Count rows of `spotify_pitchfork.csv` in a spreadsheet |
| Rows sharing one feature vector across artists (wrong title matches) | 1,580 dropped | `preprocess.flag_spotify_quality` | In the CSV, sort by `danceability` then `energy`: identical consecutive rows with different artists, e.g. *Swimming* (Mac Miller / French Kicks) |
| Final sample | 13,329 albums | §1 funnel table | Rows of `albums_clean.csv`; the funnel is recomputed independently in `sanity_checks.md` |
| Vocabulary | 5,943 words | `text.build_doc_term` + proper-noun filter | `len(res.dtm.vocab)` in the notebook; independent count in `sanity_checks.md` |
| Feature–score correlation | every abs(ρ) ≤ 0.10 | §1 | In a spreadsheet: Spearman correlation of `score` with each feature in `albums_clean.csv` |

### Q1: words carry information about sound (§2)

| claim | value | produced by | check by hand |
|---|---|---|---|
| Significant word–feature pairs | 11,514 of 53,487 (q < 0.05) | §2.1, `embedding.word_feature_embedding` | `sanity_checks.md` recomputes z with plain pandas, t with `scipy.stats.ttest_ind` and q with `scipy.stats.false_discovery_control`; all match |
| z for one word, e.g. *banjo* acousticness | +0.66 SD | §2.1 heatmap | In `albums_clean.csv`, standardise acousticness (subtract mean, divide by SD). Take the mean over albums whose review contains "banjo" minus the mean over the rest. (Word presence: search the review text in `pitchfork.db`, `content` table.) |
| Shuffled-data discoveries | 0 in each of 5 shuffles | §2.2 | Re-run the cell; any non-zero count is a red flag |
| Split-half reliability (artist split) | 0.75–0.83 for 7 features; tempo and liveness ≈ 0.5 | §2.2 | Re-run with another seed (`SEED = 1`); values move by at most about 0.01 (checked: 0.008) |
| Held-out R² (mean of 9 features, 5 artist folds) | text 0.209 (graph) / 0.198 (all words); genre 0.081 | §2.3, `data/processed/graph_heldout_prediction.csv` | Open the CSV and average `r2` by `model` |
| Graph beats bag of words | 39 of 45 fold × feature cells | §2.3 | Pivot the same CSV by fold and feature; compare the two models' columns |
| Ridge vs lasso / elastic net | 0.198 vs 0.194; ridge better on all 9 features | §2.4, `regularized_scores.csv` | Average `r2` by `model` and `feature` |
| Elastic net's L1 share | 0.1 (most ridge-like option) in 45 of 45 fits | §2.4, `regularized_chosen.csv` | Count `l1_ratio` values |

### Q2: not just genre (§3)

| claim | value | produced by | check by hand |
|---|---|---|---|
| Pairs surviving genre removal | 7,034 of 11,514 (61 %) | §3.1 | Count q < 0.05 in `word_feature_embedding_genre_resid.csv` (written by `run_pipeline.py`) |
| Heterogeneous pairs across genres | 59 of 15,561 | §3.2, `genre.heterogeneity` | `appendix/analysis_genre_embedding.ipynb` §9 (reproduces exactly) |
| Neighbours kept after genre adjustment | median 4 of 10 (mean 37.4 %) | §3.3, `neighbors.overlap_summary` | Same numbers in `appendix/knn_analysis.ipynb` (reproduces exactly) |
| Mutual pairs stable in both artist halves | 100 of 10,159 | §3.3, `neighbors.stable_mutual_pairs` | Same as above |

### Q3: space of vocabulary (§4)

| claim | value | produced by | check by hand |
|---|---|---|---|
| Variance of profiles in 3 directions | 87.3 % | §4.1 PCA | Re-run the cell |
| Word-map clusters | 12 clusters; names match their closest-to-centre words (printed above the map) | §4.2 word map | Read the printed word lists; t-SNE positions depend on the scikit-learn version, cluster memberships do not |
| Graph dimensions above the noise floor | 13 | §4.2 spectrum | In the figure, components 2–14 of the blue curve lie above the largest shuffled-data value; from 15 on they merge into the grey band |
| Agreement between musical methods | 0.73–0.94 | §4.3 matrix | Re-run with `seed=1` in `similarity_agreement_matrix`: values move by less than 0.005 (checked: 0.002) |
| Agreement with language models | Qwen3 0.06, GloVe 0.10–0.12 | §4.3 | Same |
| Mantel p-values | 0.001 for every pair tested (999 shuffles) | §4.3 | The null mean is about 0 and its SD 0.002–0.006; any observed ρ above about 0.02 is significant |
| Encoder seed-to-seed agreement | 0.007 | §4.3 | Re-run the cell |

### Q4: acoustic synonyms (§5)

| claim | value | produced by | check by hand |
|---|---|---|---|
| Qwen3 input format | instruction (SimLex 0.671, WordSim 0.656) | §5, `language_benchmark.csv` | Open the CSV |
| GloVe benchmark scores | SimLex 0.401, WordSim 0.620 | same | Published values for GloVe 6B-300d are about 0.37–0.41 and 0.60–0.65 |
| Candidate pairs | 25 listed (e.g. *ethereal ~ repeated*) | §5 table | **Needs a human read:** for each pair you want to quote, open 3–5 reviews that use each word (search the `content` table) and check that both describe the same kind of record |

### Secondary method and robustness (§6–7)

| claim | value | produced by | check by hand |
|---|---|---|---|
| Encoder median rank (5 seeds) | 422.6 ± 5.8 (ridge 615, random 1,334) | §6, `contrastive_runs.csv` | Open the CSV; the 5 encoder rows' mean and SD |
| Original run (seed 42, 10 epochs) | median rank 419.5 (first reported as 419: PyTorch takes the lower middle value), R@10 2.40 %, final training loss 3.7836 | §6.1, `contrastive.train_original` | Re-run the cell; every epoch's loss is printed and must match 4.8944 … 3.7836 |
| Uncertain matches dropped | 787 albums; profiles r ≥ 0.986; all signs kept | §7.1, `robust_uncertain_matches.csv` | Open the CSV |
| Strict / chronological prediction | graph 0.209 / 0.225; bag of words 0.198 / 0.221 | §7.2, `robust_heldout_*.csv` | Average `r2` by `model`, keeping only `subset == "all test albums"` |
| Rahim *Ideal Lives* anomaly | dropping it: 11,525 vs 11,514 significant pairs; min r of z 0.999979 | §7.3 | Find the album in `albums_clean.csv`: speechiness −0.058, instrumentalness −0.086 |

---

## 4. Known anomalies and judgement calls

1. **One album with impossible values** (Rahim, *Ideal Lives*: negative speechiness and instrumentalness). The likely cause is a track-level −1 "missing" code averaged into the album. It is kept in the sample so every number stays comparable with Milestone 2. Dropping it changes nothing material (§7.3). This is the one WARN in `sanity_checks.md`.
2. **Seven albums louder than 0 dB** (Merzbow, Wavves, Times New Viking, …). These are real clipped and lo-fi records, not errors.
3. **WordSim-353 source.** The official site was unreachable, so we used the copy bundled with gensim. SimLex-999 is the official release. Both are documented in `data/external/README.md`.
4. **GloVe coverage.** GloVe lacks some words: 945 of 999 SimLex pairs, and 3,709 of 3,738 analysis words.
5. **Qwen3 format choice.** Instruction and template tie on the benchmark mean (0.663 vs 0.662). Instruction was chosen because it wins on SimLex (similarity), the benchmark that matches the synonym question.
6. **Acoustic-synonym list.** These pairs are statistical candidates, not findings. Some contain words whose adjective use is incidental (*seven, central, longest*).
7. **Floating point and library versions.** Every result reproduced exactly on new library versions. If a future run differs in the third decimal, that is expected; differences in the first or second decimal are not.

---

## 5. What changed during verification (relative to the `mergedstuff` branch)

- **Fixed a broken merge.** The newer modules (`graph`, `genre`, `robustness`, `regularized`, `report`, `language`, `viz_genre`) and scripts had been committed to the repo root instead of `src/pfspot/` and `scripts/`, so `final_analysis.ipynb` could not import them. `viz.py` at the root (the newer version) replaced the older copy in `src/`.
- **Restored lost tests:** `test_graph.py`, `test_robustness.py`, and `test_genre.py` (moved from `src/pfspot/`).
- **Folded Noor's contrastive-encoder notebook into the main text** (Section 6): the original run is reproduced exactly by `contrastive.train_original`, followed by the five-seed analysis and the word-vector check. The original notebook is kept as `appendix/analysis_contrastive_encoder.ipynb`.
- **Added the word map** (t-SNE of the graph embedding with named clusters and labelled example words) to Section 4.2.
- **Merged Ark's `ark-knn` branch:** `neighbors.py`, its tests and `knn_analysis.ipynb`. Its analysis became §3.3 of the final notebook.
- **New code:**
  - `scripts/verify_notebook.py` and `scripts/sanity_checks.py` (the verification tools);
  - `src/pfspot/contrastive.py` and `scripts/run_contrastive.py` (encoder over seeds with a validation split);
  - the language-comparison additions in `src/pfspot/language.py` and `scripts/run_language.py`;
  - a merge script (`build_final_notebook.py`) that assembled the final notebook; it was removed once the merge was done, and the notebook itself is now the source.
- **Moved the supporting notebooks into `appendix/`** so that `final_analysis.ipynb` is the only notebook at the top level. Their outputs are unchanged (all re-verified from the new location).
- **Moved the remaining inline logic of the main notebook into modules:** `graph.fit_with_null`, `graph.cluster_words`, `graph.tsne_map`, `language.agreement_with_encoder`, `language.mantel_table`, `contrastive.nearest_words` and `viz.plot_validation_curves`, with tests (`tests/test_wrappers.py`). Every output of the main notebook is identical before and after.
- **Added a "What changed since Milestone 2" section** at the top of the main notebook.
- **Section 2.5 (feature descriptions vs correlations), added by the group:** its computation and figures were moved into `src/pfspot/feature_text.py` and `viz.plot_description_vs_correlation`, so the notebook cell only calls them; the descriptions and the text are unchanged.
- **`.gitignore`** now keeps the cached results the final notebook needs.
