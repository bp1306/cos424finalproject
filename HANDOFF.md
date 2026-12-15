> **Status (2026-12-10):** the next steps below are done, except writing the report and slides. Language comparison v2 (§5), the multi-seed encoder (§6) and every robustness item are in `final_analysis.ipynb`. All notebooks were re-verified from the raw data; see `VERIFICATION.md`. This file and `SYNTHESIS.md` are kept as a planning record.

# Handoff: state of the Pitchfork × Spotify project (2026-11-19)

Paste or attach this file in the Pitchfork/Spotify thread to pick up where this one stopped. `SYNTHESIS.md` (in this folder) has the full comparison of the three branches, the verification results and the plan.

## What this folder is

`main` + the files you sent (`graph.py`, new `viz.py`) + the genre branch's modules + new modules from this session. It is **not** a git checkout. Copy the files into your repo and commit from there.

## Done and verified

- `analysis.ipynb` and `analysis_graph_embedding.ipynb` both re-run from scratch and reproduce their committed outputs exactly (with `graph.py`/`viz.py` committed).
- `tests/`: 10 tests pass, including `test_genre.py`, now moved from `src/pfspot/` to `tests/` where its import path works.
- Genre notebook: the `ALPHA = 0.0` bug was confirmed. With 0.05 the saved counts reproduce (59 heterogeneous pairs, 115 words, 1 sign flip).
- Ridge vs lasso vs elastic net, nested and artist-grouped (`scripts/run_regularized.py`): ridge wins on all 9 features (mean R² 0.198 vs 0.194). The elastic net always chose the most ridge-like mix. Results are in `data/processed/regularized_*.csv` and §5 of `SYNTHESIS.md`.
- Contrastive encoder vs a ridge baseline on the same chronological split: the encoder retrieves better (median rank 419 vs 615).
- Prototype language comparison (`src/pfspot/language.py`): the musical representations agree with each other (0.72–0.94) and barely with Qwen3 language similarity (0.05).

## Completed on 2026-11-19 (continuation thread)

- `analysis_genre_embedding.ipynb` re-executed with `ALPHA = 0.05` (no errors). All counts quoted in the text match the outputs (59 heterogeneous pairs, 115 words, 1 sign flip, null shuffles clean).
- §12 rewritten from the actual outputs. The comparison the code makes is rock vs electronic: edge overlap 0.016 against chance 0.005, all genre pairs 1.0–3.1 %. The old "most stable neighbourhoods" list was an artefact of ties: 182 words share one neighbour, 31 share two, and only *simplicity* shares three. The cell now prints the tie counts.
- §14 updated with the re-run numbers: agreement 0.705 / 0.692 / 0.700, heterogeneous pairs 59 / 82 / 28, genre-dependent words 115 / 155 / 60, I² rank correlations 0.85 / 0.78.
- Graph notebook §6.4 and §9: "every fold and every feature" reworded (true of the averages; 39 of 45 fold × feature comparisons). PDF regenerated.
- 10 tests pass.

## Completed on 2026-11-19 (continuation thread, part 2): robustness and the final notebook

- **`final_analysis.ipynb`**: the single main notebook (≈1 min with caches). Sections: data → Q1 words carry sound information (profiles, calibration, held-out prediction, ridge vs lasso) → Q2 genre → Q3 vocabulary space (PCA, graph embedding, method agreement incl. Qwen3) → Q4 acoustic synonyms (marked preliminary) → contrastive encoder vs ridge retrieval → robustness → conclusions. Every number quoted in the text was checked against the outputs. Helpers in `src/pfspot/report.py`.
- **Robustness** (`src/pfspot/robustness.py`, `scripts/run_robustness.py`, cached in `data/processed/robust_*.csv`, ≈20 min):
  - *Uncertain matches:* dropping 787 albums (43 title collisions + 744 self-titled) leaves profiles at r ≥ 0.986 with the full sample; every significant word keeps its sign.
  - *Leakage fix:* `heldout_prediction_strict` fits the rank-normal transform, the album graph and the graph dimension (parallel analysis, 11–12 dims) on training albums only. Results are identical to three decimals (graph 0.209, bag of words 0.198); graph leads in every fold and in 38 of 45 cells.
  - *Chronological split* (train on the earliest 80 %): graph 0.225 vs bag of words 0.221 (genre 0.102). Unseen artists only: 0.216 vs 0.210. Graph wins 7 of 9 features (loses valence, liveness), so the report should say "at least as good as".
- **Tests:** 14 pass (new `tests/test_robustness.py`).
- **Requirements:** `pyarrow` added (needed to read the cached Qwen3 vectors).

## Next steps, in priority order (the plan agreed in this thread)

1. **Language comparison v2** (answers the research question):
   - choose Qwen3's word input (bare word, template, or Qwen3's instruction prompt) by its score on a human word-similarity benchmark (SimLex-999 / WordSim-353);
   - add a static embedding (e.g. GloVe from the Hugging Face hub) as a second language model;
   - Mantel permutation test for the method-agreement matrix;
   - acoustic-synonym pairs that require agreement between the graph embedding and the z-profiles, capped at 2 pairs per word.
2. ~~**Robustness:**~~ (done, see above)
   - drop albums whose title appears more than once in the Spotify CSV (uncertain matches) and compare the profiles;
   - chronological train/test split for prediction;
   - compute the rank-normal targets inside each fold in `graph.heldout_prediction` (leakage fix).
3. **Contrastive encoder:** 3–5 seeds and a validation split; add it to the method-agreement matrix.
4. ~~**Assemble `final_analysis.ipynb`**~~ (done). After steps 1 and 3, update its §5 (acoustic synonyms) and §6 (contrastive encoder) and re-execute it.
5. **Write the report, slides and contribution statement** from `final_analysis.ipynb`.

## Data needed to run anything (not included)

- `data/raw/pitchfork.db`: from github.com/nolanbconaway/pitchfork-data (84 MB)
- `data/raw/spotify_pitchfork.csv`: the Zenodo 3603330 CSV (the "output-data" file)

Extra packages for the language work: `torch`, `sentence-transformers`. Embedding the vocabulary with Qwen3-Embedding-0.6B took about 20 minutes on CPU and is cached in `data/processed/language_qwen3.parquet`, which is included.
