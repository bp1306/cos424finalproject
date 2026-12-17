"""Plotting helpers for the analysis notebook (matplotlib).

Colour conventions (one system across every figure):
* categorical identity -> fixed-order palette ``CATEGORICAL`` (never cycled)
* magnitude            -> single-hue blue ramp ``SEQ_CMAP``
* signed difference z  -> diverging blue <-> grey <-> red ``DIV_CMAP``
  (blue = feature is LOWER when the word appears, red = HIGHER)
"""

from __future__ import annotations

import re

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE, ORANGE, RED = "#2a78d6", "#eb6834", "#e34948"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
NEUTRAL = "#f0efec"

SEQ_CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIV_CMAP = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#104281", "#2a78d6", "#9ec5f4", NEUTRAL, "#f2a3a2", RED, "#a51f1f"])

# Offensive tokens that occur in quoted lyrics: kept in the analysis, masked on display.
_CENSOR = {"nigga": "n***a", "niggas": "n***as", "nigger": "n****r", "niggaz": "n***az"}


def censor(word: str) -> str:
    return _CENSOR.get(word, word)


def censor_index(df: pd.DataFrame | pd.Series):
    return df.rename(index=censor)


def set_style() -> None:
    """Thin marks, recessive grid/axes, ink-coloured text."""
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "text.color": INK, "legend.frameon": False,
        "axes.prop_cycle": mpl.cycler(color=CATEGORICAL), "lines.linewidth": 2,
    })


def _save(fig, path):
    if path:
        fig.savefig(path, bbox_inches="tight")


# --------------------------------------------------------------------------- #
# Descriptive / EDA
# --------------------------------------------------------------------------- #
def plot_score_distribution(scores: pd.Series, path=None):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bins = np.arange(-0.05, 10.15, 0.1)
    ax.hist(scores, bins=bins, color=BLUE, edgecolor=SURFACE, linewidth=0.4)
    ax.axvline(scores.mean(), color=INK2, lw=1, ls="--")
    ax.annotate(f"mean {scores.mean():.2f}", (scores.mean(), ax.get_ylim()[1] * 0.92), xytext=(-6, 0),
                textcoords="offset points", ha="right", color=INK2, fontsize=9)
    ax.set(title="Pitchfork review scores", xlabel="score (0-10)", ylabel="reviews")
    ax.grid(axis="x", visible=False)
    _save(fig, path)
    return fig


def plot_reviews_per_year(df: pd.DataFrame, path=None):
    fig, ax = plt.subplots(figsize=(7, 3))
    counts = df.groupby(df["pub_date"].dt.year).size()
    ax.bar(counts.index, counts.values, color=BLUE, width=0.8)
    ax.set(title="Reviews per publication year (analysis sample)", xlabel="", ylabel="reviews")
    ax.grid(axis="x", visible=False)
    _save(fig, path)
    return fig


def plot_genre_counts(genres: pd.DataFrame, path=None):
    """Horizontal bars of multi-hot genre counts (a review can have several genres)."""
    c = genres.sum().sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.barh(c.index, c.values, color=BLUE, height=0.7)
    for y, v in enumerate(c.values):
        ax.text(v, y, f" {v:,}", va="center", fontsize=8, color=INK2)
    ax.set(title="Genre tags (multi-label)", xlabel="reviews")
    ax.grid(axis="y", visible=False)
    _save(fig, path)
    return fig


def plot_feature_distributions(df: pd.DataFrame, features, path=None):
    n = len(features)
    ncol = 3
    fig, axes = plt.subplots(int(np.ceil(n / ncol)), ncol, figsize=(10, 2.3 * np.ceil(n / ncol)))
    for ax, f in zip(axes.ravel(), features):
        ax.hist(df[f], bins=50, color=BLUE, edgecolor=SURFACE, linewidth=0.3)
        ax.set_title(f, fontsize=10)
        ax.grid(axis="x", visible=False)
        ax.tick_params(labelsize=8)
        skew = df[f].skew()
        ax.text(0.98, 0.92, f"skew {skew:+.1f}", transform=ax.transAxes, ha="right", fontsize=8, color=INK2)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    fig.suptitle("Album-averaged Spotify audio features (raw scale)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_corr_heatmap(corr: pd.DataFrame, title: str, path=None, annot=True, figsize=(6.5, 5.5), cbar_label="Pearson r"):
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(corr.values, cmap=DIV_CMAP, norm=TwoSlopeNorm(0, -1, 1))
    ax.set_xticks(range(corr.shape[1]), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(corr.shape[0]), corr.index)
    ax.grid(False)
    if annot:
        for i in range(corr.shape[0]):
            for j in range(corr.shape[1]):
                v = corr.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if abs(v) > 0.6 else INK)
    fig.colorbar(im, ax=ax, shrink=0.75, label=cbar_label)
    ax.set_title(title)
    _save(fig, path)
    return fig


def plot_genre_feature_means(means: pd.DataFrame, path=None):
    """Heatmap of standardised feature means by genre (rows) x feature (cols)."""
    lim = np.nanmax(np.abs(means.values))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    im = ax.imshow(means.values, cmap=DIV_CMAP, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    ax.set_xticks(range(means.shape[1]), means.columns, rotation=40, ha="right")
    ax.set_yticks(range(means.shape[0]), means.index)
    ax.grid(False)
    for i in range(means.shape[0]):
        for j in range(means.shape[1]):
            v = means.values[i, j]
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7.5, color="white" if abs(v) > 0.7 * lim else INK)
    fig.colorbar(im, ax=ax, shrink=0.8, label="mean z (SD units)")
    ax.set_title("Genres differ sharply in their audio profile (standardised feature means)")
    _save(fig, path)
    return fig


def plot_score_vs_features(corr: pd.Series, path=None):
    c = corr.sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(c.index, c.values, color=[RED if v > 0 else BLUE for v in c.values], height=0.65)
    ax.axvline(0, color=AXIS, lw=0.8)
    for y, v in enumerate(c.values):
        ax.text(v, y, f" {v:+.3f} " if v >= 0 else f"{v:+.3f} ", va="center", ha="left" if v >= 0 else "right", fontsize=8, color=INK2)
    lim = max(0.12, np.abs(c).max() * 1.4)
    ax.set_xlim(-lim, lim)
    ax.set(title="Correlation of review score with each audio feature", xlabel="Spearman ρ")
    ax.grid(axis="y", visible=False)
    _save(fig, path)
    return fig


# --------------------------------------------------------------------------- #
# Embedding figures
# --------------------------------------------------------------------------- #
def plot_doc_freq(doc_freq: pd.Series, min_df: int, path=None):
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.hist(np.log10(doc_freq), bins=60, color=BLUE, edgecolor=SURFACE, linewidth=0.3)
    ax.axvline(np.log10(min_df), color=INK2, lw=1, ls="--")
    ax.set(title="Vocabulary: number of reviews containing each word", xlabel="log10(document frequency)", ylabel="words")
    ax.grid(axis="x", visible=False)
    _save(fig, path)
    return fig


def plot_top_words(emb, features, k: int = 10, alpha: float = 0.05, path=None, title=None):
    """Small multiples: for each feature, the k most positive (red) and k most negative (blue) words."""
    ncol = 3
    nrow = int(np.ceil(len(features) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 4.6 * nrow))
    for ax, f in zip(np.ravel(axes), features):
        tw = emb.top_words(f, k=k, alpha=alpha)["z"].sort_values()
        labels = [censor(w) for w in tw.index]
        ax.barh(range(len(tw)), tw.values, color=[RED if v > 0 else BLUE for v in tw.values], height=0.72)
        ax.set_yticks(range(len(tw)), labels, fontsize=8)
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.set_title(f, fontsize=10)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=8)
    for ax in np.ravel(axes)[len(features):]:
        ax.set_visible(False)
    fig.suptitle(title or "Most discriminating words per feature  (z = E[X|w] - E[X|¬w], SD units)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_word_heatmap(z: pd.DataFrame, words, title: str, path=None, sig: pd.DataFrame | None = None):
    sub = z.loc[[w for w in words if w in z.index]]
    lim = np.abs(sub.values).max()
    fig, ax = plt.subplots(figsize=(8, 0.33 * len(sub) + 1.4))
    im = ax.imshow(sub.values, cmap=DIV_CMAP, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    ax.set_xticks(range(sub.shape[1]), sub.columns, rotation=40, ha="right")
    ax.set_yticks(range(sub.shape[0]), [censor(w) for w in sub.index])
    ax.grid(False)
    for i in range(sub.shape[0]):
        for j in range(sub.shape[1]):
            v = sub.values[i, j]
            mark = "" if sig is None or sig.loc[sub.index[i], sub.columns[j]] else "·"
            txt = f"{v:+.2f}" if not mark else mark
            ax.text(j, i, txt, ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.6 * lim else INK2)
    fig.colorbar(im, ax=ax, shrink=0.8, label="z (SD units)")
    ax.set_title(title)
    _save(fig, path)
    return fig


def plot_volcano(emb, feature: str, label_k: int = 8, path=None):
    """z vs -log10(q) for one feature, with the most extreme significant words labelled."""
    z = emb.z[feature]
    q = emb.q[feature].clip(lower=1e-300)
    y = -np.log10(q)
    sig = q < 0.05
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(z[~sig], y[~sig], s=8, color=MUTED, alpha=0.4, linewidths=0, label="not significant")
    ax.scatter(z[sig], y[sig], s=10, color=np.where(z[sig] > 0, RED, BLUE), alpha=0.75, linewidths=0, label="q < 0.05")
    ax.axhline(-np.log10(0.05), color=INK2, lw=0.8, ls="--")
    lab = pd.concat([z[sig].nlargest(label_k), z[sig].nsmallest(label_k)]).index
    for w in lab:
        ax.annotate(censor(w), (z[w], y[w]), xytext=(3, 2), textcoords="offset points", fontsize=7.5, color=INK)
    ax.set(title=f"{feature}: effect size vs. significance for every word",
           xlabel="z  (SD units)", ylabel="-log10(FDR q)")
    _save(fig, path)
    return fig


def plot_reliability(rel: pd.DataFrame, path=None):
    """Mean split-half reliability per feature (min-max over splits as whiskers).

    If ``rel`` has a ``scheme`` column (e.g. "random albums" vs "by artist"), the schemes are
    drawn as grouped bars in fixed categorical order with a legend.
    """
    if "scheme" not in rel:
        rel = rel.assign(scheme="random split")
    schemes = list(dict.fromkeys(rel["scheme"]))
    s = rel.groupby(["scheme", "feature"])["reliability"].agg(["mean", "min", "max"])
    order = s.loc[schemes[0]].sort_values("mean").index
    h = 0.8 / len(schemes)
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(order) + 1.2))
    y = np.arange(len(order))
    for k, sch in enumerate(schemes):
        d = s.loc[sch].reindex(order)
        yy = y + (k - (len(schemes) - 1) / 2) * h
        ax.barh(yy, d["mean"], height=h * 0.9, color=CATEGORICAL[k], label=sch)
        ax.errorbar(d["mean"], yy, xerr=[d["mean"] - d["min"], d["max"] - d["mean"]], fmt="none", ecolor=INK2, lw=0.8)
        for yi, v in zip(yy, d["mean"]):
            ax.text(v + 0.012, yi, f"{v:.2f}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y, order)
    ax.set(xlim=(0, 1), xlabel="reliability (Spearman-Brown corrected)", title="Split-half reliability of z")
    ax.grid(axis="y", visible=False)
    if len(schemes) > 1:
        ax.legend(loc="lower right", fontsize=8)
    _save(fig, path)
    return fig


def plot_pca_words(scores: pd.DataFrame, loadings: pd.DataFrame, evr, label_words, path=None, color=None, title=None):
    """Left: words on PC1/PC2 (labelled extremes). Right: how each audio feature loads on PC1/PC2."""
    fig, (ax, axl) = plt.subplots(1, 2, figsize=(13, 6.4), gridspec_kw={"width_ratios": [1.75, 1]})
    ax.scatter(scores["PC1"], scores["PC2"], s=5, color=MUTED, alpha=0.25, linewidths=0)
    lw = [w for w in label_words if w in scores.index]
    ax.scatter(scores.loc[lw, "PC1"], scores.loc[lw, "PC2"], s=14, color=color or BLUE, zorder=3)
    for w in lw:
        ax.annotate(censor(w), (scores.loc[w, "PC1"], scores.loc[w, "PC2"]), xytext=(3, 2),
                    textcoords="offset points", fontsize=8, color=INK)
    ax.axhline(0, color=AXIS, lw=0.6)
    ax.axvline(0, color=AXIS, lw=0.6)
    ax.set(xlabel=f"PC1 ({evr[0]:.0%} of variance)", ylabel=f"PC2 ({evr[1]:.0%} of variance)",
           title=title or "Words in the 9-d feature-discrimination space (PCA)")

    for f, (a, b) in loadings[["PC1", "PC2"]].iterrows():
        axl.annotate("", (a, b), (0, 0), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.4))
        axl.text(a * 1.1, b * 1.1, f, color=INK, fontsize=9, ha="left" if a >= 0 else "right", va="center")
    lim = 0.75
    axl.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="loading on PC1", ylabel="loading on PC2",
            title="Feature loadings", aspect="equal")
    axl.axhline(0, color=AXIS, lw=0.6)
    axl.axvline(0, color=AXIS, lw=0.6)
    fig.tight_layout()
    _save(fig, path)
    return fig


def extreme_words_by_angle(scores: pd.DataFrame, n_sectors: int = 16, per_sector: int = 2) -> list[str]:
    """Pick label words spread around the PCA plane: the `per_sector` farthest words in each angular sector."""
    ang = np.arctan2(scores["PC2"], scores["PC1"])
    rad = np.hypot(scores["PC1"], scores["PC2"])
    sector = ((ang + np.pi) / (2 * np.pi) * n_sectors).astype(int).clip(0, n_sectors - 1)
    df = pd.DataFrame({"sector": sector, "rad": rad})
    return list(df.sort_values("rad", ascending=False).groupby("sector").head(per_sector).index)


def plot_raw_vs_residual(z_raw: pd.Series, z_res: pd.Series, feature: str, label_words, path=None):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(z_raw, z_res, s=6, color=BLUE, alpha=0.3, linewidths=0)
    lim = np.abs(np.r_[z_raw.values, z_res.values]).max() * 1.05
    ax.plot([-lim, lim], [-lim, lim], color=AXIS, lw=1, ls="--")
    for w in label_words:
        if w in z_raw.index:
            ax.annotate(censor(w), (z_raw[w], z_res[w]), xytext=(3, 2), textcoords="offset points", fontsize=7.5)
    r = np.corrcoef(z_raw, z_res)[0, 1]
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="z (raw features)", ylabel="z (genre-residualised features)",
           title=f"{feature}: before vs after removing genre  (r = {r:.2f})")
    _save(fig, path)
    return fig


# --------------------------------------------------------------------------- #
# Graph-embedding figures (analysis_graph_embedding.ipynb)
# --------------------------------------------------------------------------- #
def plot_spectrum(S_real, S_null, n_keep: int, path=None, n_show: int = 40):
    """Singular values of the real PPMI matrix vs embeddings built on shuffled features."""
    S_null = np.atleast_2d(S_null)
    x = np.arange(1, n_show + 1)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    lo, hi = S_null[:, :n_show].min(0), S_null[:, :n_show].max(0)
    ax.fill_between(x, lo, hi, color=MUTED, alpha=0.35, linewidth=0, label="shuffled features (range)")
    ax.plot(x, S_null[:, :n_show].mean(0), color=MUTED, lw=1.2)
    ax.plot(x, S_real[:n_show], color=BLUE, lw=2, marker="o", ms=4, label="real album graph")
    ax.axvspan(1.5, n_keep + 1.5, color=BLUE, alpha=0.07, linewidth=0)
    ax.annotate("1st component:\nword frequency", (1, S_real[0]), xytext=(10, -10), textcoords="offset points",
                fontsize=8, color=INK2, va="top")
    ax.text(n_keep / 2 + 1.5, S_real[1] * 1.15, f"kept: components 2–{n_keep + 1}",
            ha="center", fontsize=8.5, color=INK2)
    ax.set_yscale("log")
    ax.set(xlabel="component", ylabel="singular value (log scale)", title="Spectrum of the PPMI word graph")
    ax.legend(loc="upper right", fontsize=8)
    _save(fig, path)
    return fig


def plot_probe(r2: pd.DataFrame, path=None, title="How well do the word vectors encode each audio feature?",
               xlim=(0, 1.05), xlabel="cross-validated R²", fmt="{:.2f}"):
    """Grouped horizontal bars: one bar per embedding (columns of r2) for each feature (rows)."""
    order = r2.iloc[:, 0].sort_values().index
    n = r2.shape[1]
    h = 0.8 / n
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(order) + 1.3))
    for k, col in enumerate(r2.columns):
        yy = y + ((n - 1) / 2 - k) * h
        v = r2.loc[order, col]
        ax.barh(yy, v, height=h * 0.9, color=CATEGORICAL[k], label=col)
        for yi, vi in zip(yy, v):
            ax.text(max(vi, 0) + 0.01 * xlim[1], yi, fmt.format(vi), va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y, order)
    ax.set(xlim=xlim, xlabel=xlabel, title=title)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, path)
    return fig


def plot_word_map(xy: pd.DataFrame, color: pd.Series, cluster_labels: pd.Series | None = None,
                  cluster_names: dict | None = None, title: str = "", cbar_label: str = "", path=None,
                  label_words=None, label_offsets: dict | None = None):
    """2-D map of words (e.g. t-SNE), coloured by a signed value with a diverging scale."""
    lim = np.nanquantile(np.abs(color.values), 0.98)
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    sc = ax.scatter(xy.iloc[:, 0], xy.iloc[:, 1], c=color.reindex(xy.index), cmap=DIV_CMAP,
                    norm=TwoSlopeNorm(0, -lim, lim), s=7, linewidths=0, alpha=0.85)
    if cluster_labels is not None and cluster_names:
        for c, name in cluster_names.items():
            pts = xy[cluster_labels.reindex(xy.index) == c]
            if len(pts):
                cx, cy = pts.iloc[:, 0].median(), pts.iloc[:, 1].median()
                ax.text(cx, cy, name, ha="center", va="center", fontsize=8.5, color=INK, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec=AXIS, lw=0.6, alpha=0.85))
    if label_words:                      # ringed example words with leader lines (offsets in points)
        offs = label_offsets or {}
        for w in [w for w in label_words if w in xy.index]:
            x, y = xy.loc[w].iloc[0], xy.loc[w].iloc[1]
            ax.scatter([x], [y], s=34, facecolor="none", edgecolor=INK, linewidths=1.2, zorder=4)
            dx, dy = offs.get(w, (6, 6))
            ax.annotate(censor(w), (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=9.5,
                        fontstyle="italic", color=INK, zorder=5,
                        bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.8),
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    fig.colorbar(sc, ax=ax, shrink=0.6, label=cbar_label)
    ax.set_title(title)
    _save(fig, path)
    return fig


def plot_profile_heatmap(means: pd.DataFrame, title: str, path=None, cbar_label="mean z (SD units)"):
    """Rows x features heatmap of signed values (e.g. cluster mean z-profiles)."""
    lim = np.nanmax(np.abs(means.values))
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(means) + 1.6))
    im = ax.imshow(means.values, cmap=DIV_CMAP, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    ax.set_xticks(range(means.shape[1]), means.columns, rotation=40, ha="right")
    ax.set_yticks(range(means.shape[0]), means.index)
    ax.grid(False)
    for i in range(means.shape[0]):
        for j in range(means.shape[1]):
            v = means.values[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.5, color="white" if abs(v) > 0.65 * lim else INK)
    fig.colorbar(im, ax=ax, shrink=0.8, label=cbar_label)
    ax.set_title(title)
    _save(fig, path)
    return fig


def plot_heldout(res: pd.DataFrame, path=None):
    """Mean held-out R² per model (bars) with the range over folds (whiskers)."""
    per_fold = res.groupby(["model", "fold"])["r2"].mean().unstack()
    s = pd.DataFrame({"mean": per_fold.mean(1), "min": per_fold.min(1), "max": per_fold.max(1)}).sort_values("mean")
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(s) + 1.2))
    colors = [BLUE if "graph embedding" in m else MUTED for m in s.index]
    ax.barh(s.index, s["mean"], color=colors, height=0.62)
    ax.errorbar(s["mean"], range(len(s)), xerr=[s["mean"] - s["min"], s["max"] - s["mean"]], fmt="none", ecolor=INK2, lw=1)
    for y, v in enumerate(s["mean"]):
        ax.text(s["max"].iloc[y] + 0.005, y, f"{v:.3f}", va="center", fontsize=8, color=INK2)
    ax.set(xlabel="held-out R² (mean over the 9 features)", xlim=(0, s["max"].max() * 1.2),
           title="Predicting unseen albums' audio features from their review")
    ax.grid(axis="y", visible=False)
    _save(fig, path)
    return fig


def plot_validation_curves(hist: pd.DataFrame, path=None):
    """Validation median rank by epoch, one line per seed (contrastive encoder early stopping)."""
    fig, ax = plt.subplots(figsize=(6.5, 3))
    for s, h in hist.groupby("seed"):
        ax.plot(h.epoch, h.val_median_rank, lw=1.5, label=f"seed {s}")
    ax.set(xlabel="epoch", ylabel="validation median rank (lower is better)", title="Early stopping on the validation period")
    ax.legend(fontsize=8, ncol=5, loc="upper right")
    _save(fig, path)
    return fig


def plot_description_vs_correlation(pairs: pd.DataFrame, summary: pd.DataFrame, name: str, path=None):
    """Section 2.5: cosine similarity of feature descriptions vs the features' correlation across albums.

    Left panel signed Pearson r, right panel |r|; the Spearman rho and p of each panel in its corner.
    """
    d = pairs[pairs.descriptions == name]
    s = summary[summary.descriptions == name].set_index("compared with")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharex=True)
    for ax, y, key, label, lim in [(axes[0], d.pearson_r, "signed r", "Pearson r (signed)", (-1, 1)),
                                   (axes[1], d.pearson_r.abs(), "|r|", "|Pearson r| (strength only)", (0, 1))]:
        if lim[0] < 0:
            ax.axhline(0, color=MUTED, lw=1, ls="--", zorder=0)
        ax.scatter(d.cosine, y, s=40, color=BLUE, edgecolor="white", lw=1.5)
        ax.text(0.03, 0.95, f"Spearman ρ = {s.loc[key, 'spearman_rho']:.2f}\np = {s.loc[key, 'p']:.3f}",
                transform=ax.transAxes, va="top")
        ax.set(ylim=lim, xlabel="Cosine similarity of descriptions", ylabel=label)
    fig.suptitle(f"LLM embedding similarity vs measured correlation ({name} descriptions)", fontweight="bold")
    fig.tight_layout()
    _save(fig, path)
    return fig
