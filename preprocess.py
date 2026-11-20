"""Data-quality filtering, joining and feature standardisation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .data import AUDIO_FEATURES


# --------------------------------------------------------------------------- #
# Spotify data-quality flags
# --------------------------------------------------------------------------- #
def flag_spotify_quality(sp: pd.DataFrame, features: list[str] = AUDIO_FEATURES) -> pd.DataFrame:
    """Add boolean quality flags to the Spotify table.

    ``flag_sentinel``
        At least one feature is ``-1``: the CSV uses -1 as a missing-value
        placeholder (e.g. danceability can't be negative).
    ``flag_shared_vector``
        The exact same feature vector appears for two or more *different*
        artists. This happens when the Spotify lookup matched by album title
        only (e.g. French Kicks' "Swimming" got Mac Miller's "Swimming").
        Such rows can't be trusted for any of the albums involved.
    ``flag_dup_review``
        Exact duplicate artist/album key (keep first).
    """
    sp = sp.copy()
    sp["flag_sentinel"] = (sp[features] == -1).any(axis=1)

    vec = sp[features].round(6).astype(str).agg("|".join, axis=1)
    n_artists = sp.assign(_v=vec, _a=sp["key"].str.split(r"\|\|").str[0]).groupby("_v")["_a"].transform("nunique")
    sp["flag_shared_vector"] = (n_artists > 1).to_numpy()
    sp["flag_dup_review"] = sp.duplicated("key", keep="first")
    return sp


@dataclass
class MergeReport:
    """Bookkeeping for the cleaning funnel (shown as a table in the notebook)."""

    steps: list[tuple[str, int]] = field(default_factory=list)

    def add(self, name: str, n: int) -> None:
        self.steps.append((name, n))

    def to_frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self.steps, columns=["step", "n_albums"])
        df["dropped"] = (-df["n_albums"].diff()).fillna(0).astype(int)
        return df


def merge_sources(
    pf: pd.DataFrame,
    sp: pd.DataFrame,
    features: list[str] = AUDIO_FEATURES,
    min_words: int = 100,
) -> tuple[pd.DataFrame, MergeReport]:
    """Join Pitchfork reviews to Spotify features and apply quality filters.

    Returns the analysis table (one row per review) and a ``MergeReport``.
    """
    rep = MergeReport()
    rep.add("Spotify CSV rows", len(sp))
    sp = flag_spotify_quality(sp, features)

    sp_ok = sp[~sp["flag_dup_review"]]
    rep.add("drop duplicate artist/album rows", len(sp_ok))
    sp_ok = sp_ok[~sp_ok["flag_sentinel"]]
    rep.add("drop -1 sentinel (missing) features", len(sp_ok))
    sp_ok = sp_ok[~sp_ok["flag_shared_vector"]]
    rep.add("drop feature vectors shared across artists", len(sp_ok))

    keep_sp = ["key", "reviewauthor", "genre"] + features
    df = pf.merge(sp_ok[keep_sp].rename(columns={"genre": "spotify_csv_genre"}), on="key", how="inner")
    rep.add("matched to a Pitchfork review with text (<= Jan 2017)", len(df))
    df = df[df["n_words"] >= min_words]
    rep.add(f"review has >= {min_words} words", len(df))
    return df.reset_index(drop=True), rep


# --------------------------------------------------------------------------- #
# Standardisation
# --------------------------------------------------------------------------- #
def standardize(df: pd.DataFrame, cols: list[str] = AUDIO_FEATURES, method: str = "zscore") -> pd.DataFrame:
    """Put features on a common scale across albums.

    ``zscore``      (x - mean) / sd  (the scheme suggested in the feedback)
    ``rank``        rank-based inverse normal transform - robust to the heavy
                    skew of speechiness / instrumentalness / liveness.
    """
    X = df[cols].astype(float)
    if method == "zscore":
        return (X - X.mean()) / X.std(ddof=0)
    if method == "rank":
        n = len(X)
        return X.rank().apply(lambda r: stats.norm.ppf((r - 0.5) / n))
    raise ValueError(method)


def residualize(X: pd.DataFrame, covariates: pd.DataFrame) -> pd.DataFrame:
    """Remove the part of each column of ``X`` explained linearly by ``covariates``.

    Used to take genre out of the audio features: the residual is "how much
    more/less energetic is this album than a typical album of its genre(s)".
    Residuals are re-standardised to unit variance so z-values stay comparable.
    """
    C = np.column_stack([np.ones(len(covariates)), covariates.to_numpy(float)])
    beta, *_ = np.linalg.lstsq(C, X.to_numpy(float), rcond=None)
    R = X.to_numpy(float) - C @ beta
    R = (R - R.mean(0)) / R.std(0)
    return pd.DataFrame(R, index=X.index, columns=X.columns)
