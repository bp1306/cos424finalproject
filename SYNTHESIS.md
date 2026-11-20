# Milestone 3: synthesis of the three branches, and the plan to finish

_Prepared 2026-11-18 from the `main`, `genre-embeddings` and `noor-contrastive-encoder` branches, the Milestone 2 proposal and feedback. Every number below was re-run from scratch on the raw data unless marked "reported"._

## 1. Recommendation in one paragraph

Build the final project on **`main`**: the word–feature profiles and their calibration checks, plus the graph embedding. Fold in **the genre analysis** as the "is it just genre?" chapter. Add the one piece the proposal promised that nobody has built: **the comparison with a language embedding**, which is what answers the research question about "acoustic synonyms". Keep the **contrastive encoder** as a short secondary method, because it does something the others don't (it beats a linear baseline at matching reviews to albums). Its word vectors are too noisy to carry any word-level claims. Answer the staff's ridge-vs-lasso question with the nested comparison in Section 5. All of this fits one main notebook and a six-page report.

---

## 2. What each branch contributes

| Branch | Method | Headline result | Re-run status | Use in final |
|---|---|---|---|---|
| `main` `analysis.ipynb` | Word–feature profile z<sub>w,j</sub> = E[X<sub>j</sub> \| w] − E[X<sub>j</sub> \| ¬w] (Prof. Ribeiro's suggestion), Welch tests, BH-FDR, permutation null, split-half reliability, genre residualisation, PCA | 11,514 of 53,487 word–feature pairs significant; 0 false discoveries on shuffled rank-normal data; reliability 0.75–0.84 for 7 of 9 features; 61% of pairs survive genre adjustment; 3 PCs explain 87% | **Reproduces exactly** (48 s) | Core (Sections 1–3 of the report) |
| `main` `analysis_graph_embedding.ipynb` | Album kNN graph A, word graph WᵀAW, PPMI, truncated SVD (13 dims chosen against a shuffled null) | Best word neighbourhoods; held-out R² 0.209 vs 0.198 bag of words, 0.081 genre only; artist-disjoint halves agree at r ≈ 0.6 | **Reproduces exactly** once your `graph.py` and the new `viz.py` are added (they were never committed) | Core (main representation) |
| `genre-embeddings` | Within-genre profiles, noise-corrected cross-genre agreement, Cochran's Q / I², multivariate heterogeneity | Genres agree (corrected r ≈ 0.7–0.97, reported) except rap; only 59 of 15,561 word–feature pairs differ between genres (re-run); the words that differ are **genre and production words** (*folk* in pop +0.73 SD vs +0.05 in folk, reported); descriptive words (*ethereal, delicate, melancholy*) are consistent | Heterogeneity counts (59 pairs, 115 words, 1 sign flip) reproduce **only with `ALPHA = 0.05`**; the committed `ALPHA = 0.0` makes every count 0 | Core (the "is it just genre?" chapter) |
| `noor-contrastive-encoder` | CLIP-style two-tower encoder (word-average + MLP vs feature MLP), chronological 80/20 split | Recall@10 2.4% vs 0.38% random (reported); word neighbours mostly noise (*dark* → *meticulous, keys, popularity*) | Not re-run (single seed). A ridge baseline on the identical split gets Recall@10 **1.95%** and median rank 615 vs the encoder's 419, so **the encoder beats the linear baseline** at retrieval | Secondary method / robustness |

### Why these choices

* **The profiles are the backbone.** They are interpretable (each coordinate is a feature in SD units), they follow the method in the feedback, and they are the most thoroughly checked result we have.
* **The graph embedding is the strongest representation.** It gives the best held-out prediction, the most coherent neighbours, and it is stable to k, scaling and same-artist links (agreement ≥ 0.95).
* **The genre chapter has the most surprising finding.** Descriptive words mean the same thing in every genre; genre words don't. That is a clear answer to the proposal's plan to "investigate genre-specific words".
* **The contrastive encoder is honest but thin.** It beats the ridge baseline at retrieval, which is worth one paragraph and one table. It is one seed and 10 epochs, with the loss still falling and no validation set. Its word space should not be used for word-level claims.

---

## 3. New results from this synthesis (prototype)

### 3.1 Do the different representations reach the same conclusion? (the proposal's "main question")

Spearman correlation of word–word cosine similarities over the 3,738 words with a significant profile (200,000 random word pairs):

| | z-profile | z (genre-adjusted) | graph | language (Qwen3) |
|---|---|---|---|---|
| z-profile | 1 | 0.94 | 0.80 | 0.05 |
| z (genre-adjusted) | | 1 | 0.72 | 0.05 |
| graph embedding | | | 1 | 0.05 |
| language (Qwen3-Embedding-0.6B) | | | | 1 |

The three musical representations agree strongly. The language embedding is almost unrelated to them: 0.05, against 0.001 for shuffled word labels. So **the music-based similarity between words is close to orthogonal to their ordinary meaning**, which is the precondition for "acoustic synonyms".

### 3.2 Acoustic synonyms: promising, but the method needs two fixes first

Pairs in the top 0.5% of graph similarity and bottom 10% of language similarity include *patient ~ post-rock*, *spare ~ singer-songwriter*, *swagger ~ kids*, *comforting ~ multi-instrumentalist*. Two problems must be fixed before reporting them:

1. **Bare words are a poor input to Qwen3.** Its "most similar" pairs are often surface look-alikes (*son/sonic*, *filled/filler*). Embed each word *in context*: average the embeddings of 20–50 review sentences containing the word, or use a template such as "music described as *w*".
2. **One dense region dominates.** Quiet singer-songwriter vocabulary fills most of the list. Limit each word to one or two pairs, or rank by distance relative to each word's own neighbourhood.

Code: `src/pfspot/language.py` (embeddings cached in `data/processed/language_qwen3.parquet`; 20 min on CPU).

---

## 4. Problems found, all fixable

| # | Problem | Where | Fix |
|---|---|---|---|
| 1 | `graph.py` and five plotting functions in `viz.py` were never committed, so the graph notebook can't run from the repo | `main` | Commit the versions you sent today (they reproduce the notebook exactly) |
| 2 | `ALPHA = 0.0` makes every significance count 0 on re-run | `analysis_genre_embedding.ipynb` cell 2 | Set `ALPHA = 0.05` and re-run |
| 3 | Debug cells and a local path (`/Users/...`) in the output | genre notebook cells 8–10 | Delete those cells |
| 4 | Text quotes numbers "from our first run" that differ from the outputs shown | genre notebook §12 and §14 | Re-run, then update the text from the outputs |
| 5 | `test_genre.py` is in `src/pfspot/` but its import path assumes `tests/` | genre branch | Move it to `tests/` |
| 6 | "Wins in every fold and for every feature" is true of the averages only; at fold × feature level it is 39 of 45 | graph notebook §6.4 and §9 | Reword |
| 7 | Hidden leakage in held-out prediction: rank-normal targets and the 13-dim cut are computed on all albums | `graph.heldout_prediction` | Compute both inside each training fold (small effect expected; check it) |
| 8 | Proposal promised a date-based train/test split; `main` uses artist-grouped folds | all | Keep artist folds as primary; add the chronological split (Noor's) as a robustness check |
| 9 | Contrastive encoder: one seed, no validation set, loss still falling | contrastive notebook | 3–5 seeds, validation split for early stopping; report mean ± sd |
| 10 | Notebook headers say "Authors: [add names]" | all | Fill in |

---

## 5. Answer to the Milestone 2 feedback: ridge or lasso, and which hyperparameters?

**Short answer: ridge.** We tested this directly instead of arguing it. `scripts/run_regularized.py` (`src/pfspot/regularized.py`) predicts each of the 9 audio features from the 5,943 word indicators:
- **Outer loop:** 5 artist-grouped folds for the test score.
- **Inner loop:** 3 artist-grouped folds inside each training part, used only to tune the hyperparameters.
- **Penalty:** chosen separately for each audio feature.

The test folds never touch tuning.

| feature | ridge R² | lasso / elastic-net R² | ridge − EN |
|---|---|---|---|
| speechiness | 0.268 | 0.261 | +0.007 |
| energy | 0.252 | 0.247 | +0.005 |
| danceability | 0.242 | 0.238 | +0.003 |
| acousticness | 0.236 | 0.228 | +0.008 |
| valence | 0.228 | 0.224 | +0.004 |
| loudness | 0.215 | 0.210 | +0.004 |
| instrumentalness | 0.205 | 0.202 | +0.003 |
| tempo | 0.072 | 0.069 | +0.003 |
| liveness | 0.069 | 0.064 | +0.005 |
| **mean** | **0.198** | **0.194** | +0.004 |

What the run shows:

* **Ridge predicts slightly better.** It wins on every feature and in every fold's average, and in 38 of 45 fold × feature pairs. The gap is small (0.004 R²) but consistent.
* **The data reject the lasso.** The elastic net could choose the L1 share from {1.0 (pure lasso), 0.5, 0.1}. It chose 0.1, the most ridge-like option, in all 45 fits, so even our grid's least-sparse setting was not ridge-like enough. This fits the signal being spread thinly over hundreds of correlated words rather than concentrated in a few.
* **Lasso's word selection is unstable.** The elastic net keeps 323–1,135 words per fit (median 691). The selected sets overlap by only about half between folds (Jaccard 0.46–0.53). Near-synonyms such as *drone/drones/droning* compete for the same signal, and L1 keeps one more or less arbitrarily. That makes lasso coefficients a poor basis for claims about individual words. Ridge shrinks correlated words together instead.
* **Hyperparameters to tune.**
  * Ridge: the penalty α, one per feature. Inner CV chose α = 1,000 every time, well inside the grid 10⁻¹ to 10⁶.
  * Lasso: its penalty λ.
  * Elastic net: λ plus the L1/L2 mix.
  * Upstream choices with the same effect: the vocabulary thresholds (min 100 reviews, max 50%), and whether word indicators are rescaled (we keep them binary so coefficients are in SD per word).
  * For the graph embedding: the neighbour count k and the dimension (chosen against a shuffled null; already shown insensitive).
  * Tune all of them only inside training folds.
* **It also validates the graph notebook.** That notebook's `RidgeCV` grid stopped at 10⁴, and its chosen α was 1,000 (once 3,162), never at the edge. Its bag-of-words baseline was therefore not handicapped, and the nested ridge here reproduces its R² (0.198) exactly. The graph embedding's lead over bag-of-words (0.209 vs 0.198) stands.

Suggested report text: *"We use ridge regression. In nested, artist-grouped cross-validation it outperforms lasso and elastic net on all nine features. When allowed to choose, the elastic net always picked the most ridge-like mixing we offered, and lasso's selected words changed by half from fold to fold. Text signal about sound is spread across many correlated words, which is the setting where an L2 penalty is appropriate. The penalty strength was tuned by inner cross-validation within each training fold."*

---

## 6. Final storyline (report and notebook)

One research question, four sub-questions, one section each:

1. **Do critics' words carry information about measured sound?** Yes: z-profiles with calibration (permutation null, reliability), plus held-out prediction (text R² ≈ 0.2 vs genre 0.08).
2. **Is that just genre?** Partly. Residualisation keeps about 60% of the effects. The genre chapter shows *descriptive* words are shared across genres while *genre* words change meaning.
3. **What does the space of critical vocabulary look like, and do different methods agree?** It is low-dimensional (3 PCs ≈ 87%), the graph embedding gives the best neighbourhoods, and all musical representations agree (0.72–0.94).
4. **Does music connect English in new ways ("acoustic synonyms")?** Musical similarity is nearly unrelated to linguistic similarity (0.05), so yes in aggregate. Then show 6–10 vetted pairs after the fixes in 3.2.

Side findings worth one sentence each:
- emotion words barely move Spotify valence, while texture words do;
- scores are unrelated to sound (|ρ| ≤ 0.10).

### Single main notebook (`final_analysis.ipynb`), all logic in `src/pfspot/`

1. Data and cleaning funnel (from `analysis.ipynb` §2–3)
2. Word–feature profiles and checks (§5–6)
3. Prediction and the ridge/lasso comparison (`regularized.py`, `graph.heldout_prediction`)
4. Genre: residualised profiles plus the genre-heterogeneity results (`genre.py`)
5. Graph embedding: construction, dimension choice, neighbours, clusters (`graph.py`)
6. Do the methods agree? Similarity agreement matrix including the contrastive encoder (`language.py`)
7. Acoustic synonyms (`language.py`)
8. Robustness: rank-normal vs z-score, artist vs chronological split, uncertain matches excluded (the proposal's promised check), seeds
9. Conclusions and limitations

Keep the three existing notebooks as linked appendices.

### Figures for the 6-page report (suggested)

1. Cleaning funnel and genre mix (small table)
2. Probe heatmap: words with predictable meaning (sanity check)
3. Top words per feature, raw vs genre-adjusted (or the speechiness raw-vs-residual scatter)
4. Held-out R² by model and feature, including ridge vs lasso
5. Genre: *folk* / *pop* / *instrumental* across genres next to consistent words
6. Similarity-agreement matrix (methods vs language)
7. Word map (t-SNE of the graph embedding) with acoustic-synonym pairs marked

---

## 7. Who does what (proposal roles; please confirm)

| Person | Proposal role | Milestone 3 task |
|---|---|---|
| Noor | Review text and data provenance | Contrastive encoder: seeds, validation split, then add it to the method-agreement matrix |
| Ark | Matching and exclusions | "Uncertain matches" robustness check (drop albums whose title appears more than once in the CSV) |
| Grace | Genre analysis and sensitivity | Genre fixes 2–5, then the genre section of the notebook and report |
| Brian | Notebook and scripts | Commit `graph.py`/`viz.py`, build `final_analysis.ipynb`, ridge/lasso and language sections, fresh-clone re-run |
| Darren | Write-up and figures | Report and slides; choose figures from the list above |

Contribution statement: the repo must include a short description of each person's contribution. The git history and notebook paths suggest the genre branch was run on Darren's machine and the contrastive branch on Noor's. Check that the statement matches who actually did the work.

## 8. Timeline to the deadline

1. **Days 1–2:** fix problems 1–6 and commit; re-run all three notebooks from a fresh clone.
2. **Days 2–4:** language comparison with in-context word embeddings; contrastive seeds; uncertain-match robustness; chronological-split robustness.
3. **Days 4–5:** assemble `final_analysis.ipynb`, execute it top to bottom, freeze the figures.
4. **Days 5–7:** report (6 pages + appendix), 8-minute slides (about 8 slides, 1 per minute), AI disclosure, contribution statement; a teammate re-runs everything from scratch using the README.

## 9. AI disclosure notes (for the report)

The proposal's disclosure says Claude was used extensively for coding. For the final report, say how each item was used for idea generation, coding, feedback and anything else. Add a paragraph on verification. Examples from this round:
- notebooks re-executed from a clean environment and compared with the committed outputs;
- the `ALPHA = 0.0` bug caught by recomputing the counts;
- the "every fold and feature" claim checked against the per-fold table;
- the fast ridge solver checked against scikit-learn to 10⁻¹⁵;
- a linear baseline added before crediting the contrastive encoder.

A useful limitation to report: AI-written prose can state results more strongly than the data support (item 6 above). Every claim was checked against the output it cites.
