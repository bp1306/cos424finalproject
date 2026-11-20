"""Helpers for final_analysis.ipynb: load cached results and turn them into summary tables.

Expensive computations are run once by scripts and cached in ``data/processed``:

* ``graph_heldout_prediction.csv``       graph.heldout_prediction (analysis_graph_embedding.ipynb)
* ``regularized_*.csv``                  scripts/run_regularized.py (ridge vs lasso / elastic net)
* ``robust_*.csv``                       scripts/run_robustness.py (strict held-out, chronological, uncertain matches)
* ``language_qwen3.parquet``             language.language_vectors (Qwen3-Embedding-0.6B)
"""

from __future__ import annotations

import re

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
# Retrieval baseline for the contrastive encoder (same chronological split as its notebook)
# --------------------------------------------------------------------------- #
#: Results reported by analysis_contrastive_encoder.ipynb (one seed, 10 epochs).
ENCODER_REPORTED = {"R@1": 0.0026, "R@5": 0.0158, "R@10": 0.0240, "median rank": 419.0, "mean rank": 644.3}


def _retrieval_metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    d = ((pred[:, None, :] - true[None, :, :]) ** 2).sum(-1)          # review x album distances
    rank = (d < d[np.arange(len(d)), np.arange(len(d))][:, None]).sum(1) + 1
    return {"R@1": (rank <= 1).mean(), "R@5": (rank <= 5).mean(), "R@10": (rank <= 10).mean(),
            "median rank": float(np.median(rank)), "mean rank": float(rank.mean())}


def retrieval_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Review -> album retrieval on the contrastive encoder's chronological 80/20 split.

    Baseline: ridge regression from word indicators to the 9 standardised features (penalty chosen
    on the last 20 % of the training period), then rank test albums by distance to the prediction.
    The encoder row is the value reported by its own notebook.
    """
    from . import text
    from .regularized import _ridge_svd_fit

    F = AUDIO_FEATURES
    d = df.assign(pub_date=pd.to_datetime(df["pub_date"])).sort_values("pub_date").reset_index(drop=True)
    k = int(len(d) * 0.8)
    tr, te = d.iloc[:k], d.iloc[k:]
    mu, sd = tr[F].mean(), tr[F].std()
    Xtr, Xte = ((tr[F] - mu) / sd).to_numpy(), ((te[F] - mu) / sd).to_numpy()
    dtm = text.build_doc_term(tr["content"], min_df=100, max_df=0.5)
    dtm = dtm.subset(text.capitalization_ratio(tr["content"], dtm.vocab).to_numpy() <= 0.8)
    w2i = {w: i for i, w in enumerate(dtm.vocab)}
    Wtr = np.asarray(dtm.D.todense(), dtype=float)
    Wte = np.zeros((len(te), len(w2i)))
    for r, doc in enumerate(te["content"]):
        for tok in set(re.findall(text.TOKEN_PATTERN, str(doc).lower())):
            if tok in w2i:
                Wte[r, w2i[tok]] = 1
    kv = int(len(tr) * 0.8)
    alphas = np.logspace(0, 4, 9)
    B = _ridge_svd_fit(Wtr[:kv] - Wtr[:kv].mean(0), Xtr[:kv] - Xtr[:kv].mean(0), alphas)
    val = {a: ((Xtr[kv:] - ((Wtr[kv:] - Wtr[:kv].mean(0)) @ B[a] + Xtr[:kv].mean(0))) ** 2).mean() for a in alphas}
    a = min(val, key=val.get)
    Ba = _ridge_svd_fit(Wtr - Wtr.mean(0), Xtr - Xtr.mean(0), [a])[a]
    P = (Wte - Wtr.mean(0)) @ Ba + Xtr.mean(0)
    n = len(te)
    rows = {
        "random (expected)": {"R@1": 1 / n, "R@5": 5 / n, "R@10": 10 / n, "median rank": (n + 1) / 2, "mean rank": (n + 1) / 2},
        "ridge on words (baseline)": _retrieval_metrics(P, Xte),
        "contrastive encoder (reported, 1 seed)": ENCODER_REPORTED,
    }
    out = pd.DataFrame(rows).T
    out.attrs.update({"n_train": len(tr), "n_test": n, "alpha": a, "vocab": len(w2i)})
    return out
