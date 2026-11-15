"""Figures for the genre-specific embedding (kept apart from viz.py)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

# diverging blue <-> red with a neutral grey midpoint (no hue at zero)
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#1f5fa8", "#7fa6d4", "#f0efec", "#e08a7a", "#b3261e"])
SEQUENTIAL = LinearSegmentedColormap.from_list("grey_blue", ["#f0efec", "#7fa6d4", "#1f5fa8"])


def _save(fig, path):
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def _censor(w: str) -> str:
    try:
        from pfspot.viz import censor
        return censor(w)
    except Exception:
        return w


def plot_agreement(M: pd.DataFrame, title: str, vmin: float = -1, vmax: float = 1, path=None):
    """Genre x genre matrix (correlations or overlaps) with values printed in cells."""
    n = len(M)
    fig, ax = plt.subplots(figsize=(0.75 * n + 2.2, 0.65 * n + 1.4))
    seq = vmin >= 0
    im = ax.imshow(M.to_numpy(), cmap=SEQUENTIAL if seq else DIVERGING,
                   norm=None if seq else TwoSlopeNorm(0, vmin, vmax), vmin=vmin if seq else None,
                   vmax=vmax if seq else None)
    ax.set_xticks(range(n), M.columns, rotation=45, ha="right")
    ax.set_yticks(range(n), M.index)
    for i in range(n):
        for j in range(n):
            v = M.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(v) > 0.6 * max(abs(vmin), vmax) else "#222")
    ax.set_title(title)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return _save(fig, path)


def plot_word_by_genre(emb, words: list[str], alpha: float = 0.05, ncols: int = 3, lim: float | None = None, path=None):
    """Small multiples: one genre x feature heatmap of z per word. A dot marks
    pairs that are not significant within that genre; blank = word too rare."""
    words = [w for w in words if w in set(emb.vocab)]
    nrows = int(np.ceil(len(words) / ncols))
    G, F = len(emb.genres), len(emb.features)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * (0.42 * F + 0.6) + 1.6, nrows * (0.32 * G + 0.7) + 1.4),
                             squeeze=False)
    fig.subplots_adjust(hspace=0.3, wspace=0.08)
    if lim is None:
        lim = np.nanpercentile(np.abs(np.concatenate([emb.word(w).to_numpy().ravel() for w in words])), 98)
    last_row = {c: max(r for r in range(nrows) if r * ncols + c < len(words)) for c in range(min(ncols, len(words)))}
    for k, (ax, w) in enumerate(zip(axes.flat, words)):
        Z, Q = emb.word(w).to_numpy(), emb.word(w, "q").to_numpy()
        im = ax.imshow(np.ma.masked_invalid(Z), cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
        yi, xi = np.nonzero(np.isfinite(Z) & ~(Q < alpha))
        ax.scatter(xi, yi, s=6, c="#555")
        ax.set_title(_censor(w))
        ax.grid(False)
        r, c = divmod(k, ncols)
        ax.set_xticks(range(F), emb.features if r == last_row[c] else [], rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(G), emb.genres if c == 0 else [], fontsize=7)
    for ax in list(axes.flat)[len(words):]:
        ax.axis("off")
    fig.colorbar(im, ax=axes, shrink=0.6, label="z (within-genre SD)")
    return _save(fig, path)


def plot_feature_across_genres(emb, het: pd.DataFrame, feature: str, words: list[str], path=None):
    """Dot plot: for each word, its z on one feature in every genre, with the
    pooled estimate as a vertical tick. Spread around the tick is heterogeneity."""
    j = emb.features.index(feature)
    words = [w for w in words if w in set(emb.vocab)]
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(words) + 1.2))
    cmap = plt.get_cmap("tab10")
    vocab = list(emb.vocab)
    for gi, g in enumerate(emb.genres):
        zs = [emb.z[gi, vocab.index(w), j] for w in words]
        ax.scatter(zs, range(len(words)), s=36, color=cmap(gi % 10), label=g,
                   edgecolor="white", linewidth=1, zorder=3)
    h = het[het.feature == feature].set_index("word")
    for i, w in enumerate(words):
        if w in h.index:
            ax.plot([h.at[w, "pooled_z"]] * 2, [i - 0.3, i + 0.3], color="#222", lw=2, zorder=4)
    ax.axvline(0, color="#999", lw=1, zorder=1)
    ax.set_yticks(range(len(words)), [_censor(w) for w in words])
    ax.invert_yaxis()
    ax.set_xlabel(f"z on {feature} (within-genre SD); black tick = pooled")
    ax.grid(axis="x", color="#e6e6e6", zorder=0)
    ax.legend(frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    ax.set_title(f"How the {feature} association of each word varies by genre")
    fig.tight_layout()
    return _save(fig, path)


def plot_heterogeneity_volcano(het: pd.DataFrame, feature: str, label_top: int = 12, alpha: float = 0.05, path=None):
    """I^2 against -log10 heterogeneity p for one feature; labelled = most heterogeneous."""
    h = het[het.feature == feature]
    fig, ax = plt.subplots(figsize=(6.8, 5))
    sig = h.het_q < alpha
    ax.scatter(h.I2[~sig], -np.log10(h.het_p[~sig]), s=8, c="#c9c9c9", label="not significant")
    ax.scatter(h.I2[sig], -np.log10(h.het_p[sig]), s=10, c="#1f5fa8", label=f"het q < {alpha}")
    for _, r in h.nsmallest(label_top, "het_p").iterrows():
        ax.annotate(_censor(r.word), (r.I2, -np.log10(r.het_p)), fontsize=7, xytext=(3, 2), textcoords="offset points")
    ax.set_xlabel("I² (share of cross-genre spread beyond noise)")
    ax.set_ylabel("-log10 heterogeneity p")
    ax.set_title(f"Words whose {feature} association depends on genre")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return _save(fig, path)
