#!/usr/bin/env python3
"""Ridge vs lasso vs elastic net (nested, artist-grouped CV). Writes data/processed/regularized_*.csv.

    python scripts/run_regularized.py [--n-jobs 3]
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402

from pfspot import data, pipeline, preprocess as pp, regularized as rg  # noqa: E402
from pfspot.data import AUDIO_FEATURES as FEATURES  # noqa: E402
from pfspot.graph import grouped_folds  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n-jobs", type=int, default=3)
args = ap.parse_args()

res = pipeline.run()
df, dtm = res.df, res.dtm
Y = pp.standardize(df, FEATURES, method="rank").to_numpy()     # same targets as the graph notebook
groups = df["artist"].to_numpy()
out = data.PROCESSED_DIR
out.mkdir(parents=True, exist_ok=True)

# 1. Was the graph notebook's bag-of-words ridge limited by its alpha grid (1e-3 .. 1e4)?
edge = []
for fold, (tr, te) in enumerate(grouped_folds(groups, 5, 0)):
    m = RidgeCV(alphas=np.logspace(-3, 4, 15), alpha_per_target=True).fit(dtm.D[tr], Y[tr])
    edge.append(pd.Series(m.alpha_, index=FEATURES, name=fold))
edge = pd.concat(edge, axis=1)
print("Graph-notebook RidgeCV on bag of words: chosen alpha per feature and fold (grid max 1e4)\n", edge.round(1))
edge.to_csv(out / "regularized_original_grid_alphas.csv")

# 2. Nested ridge with a wider grid
t0 = time.time()
r_sc, r_ch = rg.ridge_nested(dtm.D, Y, groups)
print(f"ridge done in {time.time() - t0:.0f}s")
# 3. Nested lasso / elastic net
t0 = time.time()
e_sc, e_ch, e_coefs = rg.enet_nested(dtm.D, Y, groups, n_jobs=args.n_jobs)
print(f"lasso / elastic net done in {time.time() - t0:.0f}s")

name = dict(enumerate(FEATURES))
scores = pd.concat([r_sc.assign(model="ridge"), e_sc.assign(model="lasso / elastic net")])
scores["feature"] = scores.target.map(name)
chosen = pd.concat([r_ch.assign(model="ridge"), e_ch.assign(model="lasso / elastic net")])
chosen["feature"] = chosen.target.map(name)
stab = rg.selection_stability(e_coefs, len(FEATURES)).rename(index=name)
scores.to_csv(out / "regularized_scores.csv", index=False)
chosen.to_csv(out / "regularized_chosen.csv", index=False)
stab.to_frame("selected-word Jaccard across folds").to_csv(out / "regularized_stability.csv")

print("\nHeld-out R^2 (mean over 5 artist-grouped folds)")
print(scores.groupby(["model", "feature"]).r2.mean().unstack().round(3))
print("\nMean R^2 over features:", scores.groupby("model").r2.mean().round(3).to_dict())
print("\nPer-fold mean R^2 (paired comparison):")
print(scores.groupby(["model", "fold"]).r2.mean().unstack().round(3))
print("\nChosen hyperparameters:")
print(chosen.groupby(["model", "feature"]).agg(alpha=("alpha", "median")).unstack(0).round(4))
print(e_ch.assign(feature=e_ch.target.map(name)).groupby("feature")[["l1_ratio", "n_nonzero"]].median())
print("\nLasso / elastic net selected-word stability across folds (Jaccard):\n", stab.round(2))
