"""Helpers for final_analysis.ipynb: load cached results and turn them into summary tables.

Expensive computations are run once by scripts and cached in ``data/processed``:

* ``graph_heldout_prediction.csv``       graph.heldout_prediction (analysis_graph_embedding.ipynb)
* ``regularized_*.csv``                  scripts/run_regularized.py (ridge vs lasso / elastic net)
* ``robust_*.csv``                       scripts/run_robustness.py (strict held-out, chronological, uncertain matches)
* ``language_qwen3.parquet``             language.language_vectors (Qwen3-Embedding-0.6B)
"""

from __future__ import annotations


import numpy as np
import pandas as pd

from .data import AUDIO_FEATURES, PROCESSED_DIR

MODEL_ORDER = ["genre tags", "text-only graph", "z-profiles", "bag of words", "graph embedding",
               "genre + graph embedding"]


def require(name: str) -> pd.DataFrame:
    path = PROCESSED_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run the script named in pfspot/report.py's docstring first")
    return pd.read_csv(path)


# --------------------------------------------------------------------------- #
# Held-out prediction
# --------------------------------------------------------------------------- #
def heldout_summary(scores: pd.DataFrame, split_col: str = "fold") -> pd.DataFrame:
    """Mean R² over features per model, with mean / min / max over splits."""
    per_split = scores.groupby(["model", split_col])["r2"].mean().unstack()
    out = pd.DataFrame({"mean R²": per_split.mean(1), "min over splits": per_split.min(1),
                        "max over splits": per_split.max(1)})
    return out.reindex([m for m in MODEL_ORDER if m in out.index])


def heldout_by_feature(scores: pd.DataFrame) -> pd.DataFrame:
    t = scores.groupby(["model", "feature"])["r2"].mean().unstack()
    return t.reindex([m for m in MODEL_ORDER if m in t.index])[AUDIO_FEATURES]


def wins(scores: pd.DataFrame, a: str, b: str, split_col: str = "fold") -> tuple[int, int]:
    """How many (split, feature) cells model ``a`` beats model ``b`` in."""
    p = scores.pivot_table(index=[split_col, "feature"], columns="model", values="r2")
    return int((p[a] > p[b]).sum()), len(p)


def robustness_designs() -> pd.DataFrame:
    """Mean held-out R² per model under the three evaluation designs (requires the robustness cache)."""
    orig = require("graph_heldout_prediction.csv")
    strict = require("robust_heldout_artist.csv")
    chrono = require("robust_heldout_chronological.csv")
    cols = {
        "artist folds (original)": orig.groupby("model").r2.mean(),
        "artist folds (strict)": strict[strict.subset == "all test albums"].groupby("model").r2.mean(),
        "chronological": chrono[chrono.subset == "all test albums"].groupby("model").r2.mean(),
        "chronological, unseen artists": chrono[chrono.subset == "unseen artists"].groupby("model").r2.mean(),
    }
    return pd.DataFrame(cols).reindex(MODEL_ORDER)


# --------------------------------------------------------------------------- #
# Ridge vs lasso
# --------------------------------------------------------------------------- #
def regularized_summary() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sc = require("regularized_scores.csv")
    ch = require("regularized_chosen.csv")
    st = pd.read_csv(PROCESSED_DIR / "regularized_stability.csv", index_col=0).T
    by_feat = sc.groupby(["feature", "model"]).r2.mean().unstack().loc[AUDIO_FEATURES]
    by_feat["ridge − lasso/EN"] = by_feat["ridge"] - by_feat["lasso / elastic net"]
    return by_feat, ch, st


# --------------------------------------------------------------------------- #
# Misc
# --------------------------------------------------------------------------- #
def wide(long: pd.DataFrame, value: str = "z") -> pd.DataFrame:
    return long.pivot(index="word", columns="feature", values=value)[AUDIO_FEATURES]


def shuffled_agreement(E: pd.DataFrame, other: pd.DataFrame, words, seed: int = 0) -> float:
    """Agreement of ``E`` with ``other`` after shuffling ``other``'s word labels (a null value)."""
    from .language import similarity_agreement_matrix
    sh = other.loc[list(words)].copy()
    sh.index = np.random.default_rng(seed).permutation(sh.index)
    return float(similarity_agreement_matrix({"a": E, "b": sh}, words).iloc[0, 1])


# --------------------------------------------------------------------------- #
# Contrastive encoder (scripts/run_contrastive.py) and language models (scripts/run_language.py)
# --------------------------------------------------------------------------- #
def contrastive_summary() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-seed encoder table, summary with encoder mean ± sd, ridge baseline and random retrieval)."""
    runs = require("contrastive_runs.csv")
    cols = ["R@1", "R@5", "R@10", "median rank", "mean rank"]
    enc = runs[runs.model == "contrastive encoder"]
    per_seed = enc.set_index("seed")[cols + ["best_epoch", "test_median_rank_before_refit"]]
    per_seed.index = per_seed.index.astype(int)
    summ = pd.DataFrame({
        f"contrastive encoder, mean of {len(enc)} seeds": enc[cols].mean(),
        "contrastive encoder, sd across seeds": enc[cols].std(),
        "ridge on words (same split and protocol)": runs[runs.model == "ridge on words"][cols].iloc[0],
        "random (expected)": runs[runs.model == "random (expected)"][cols].iloc[0],
    }).T
    return per_seed, summ


def contrastive_word_vectors() -> dict[int, pd.DataFrame]:
    cw = pd.read_parquet(PROCESSED_DIR / "contrastive_word_vectors.parquet")
    return {int(s): g.drop(columns="seed") for s, g in cw.groupby("seed")}


def language_vectors() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """(Qwen3 vectors in the benchmark-chosen format, GloVe vectors, chosen format)."""
    q = pd.read_parquet(PROCESSED_DIR / "language_qwen3.parquet")
    g = pd.read_parquet(PROCESSED_DIR / "language_glove.parquet")
    fmt = require("language_choice.csv").iloc[0, 1]
    return q, g, fmt


def adjectives() -> set[str]:
    from .language import EXTERNAL
    return set((EXTERNAL / "wordnet_adjectives.txt").read_text().split())
