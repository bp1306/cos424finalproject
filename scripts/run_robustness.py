#!/usr/bin/env python3
"""Robustness checks for final_analysis.ipynb. Writes data/processed/robust_*.csv (~20 min).

1. Uncertain Spotify matches: profiles without albums whose title belongs to several artists.
2. Strict held-out prediction (all transforms, graphs and the graph dimension fitted on
   training albums only), artist-grouped 5 folds.
3. The same on a chronological split (train on the earliest 80 % of reviews).

    python scripts/run_robustness.py [--skip-prediction]
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfspot import data, pipeline, preprocess as pp, robustness as rb  # noqa: E402
from pfspot.data import AUDIO_FEATURES as FEATURES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--skip-prediction", action="store_true")
args = ap.parse_args()

out = data.PROCESSED_DIR
out.mkdir(parents=True, exist_ok=True)
res = pipeline.run()
df, dtm = res.df, res.dtm
sp = data.load_spotify()

# 1. uncertain matches
flags = rb.uncertain_title_mask(sp, df, data.load_pitchfork())
print(flags.sum())
unc = flags["uncertain_match"].to_numpy()
X = pp.standardize(df, FEATURES, method="rank")
X_sub = pp.standardize(df[~unc], FEATURES, method="rank")
table, _, _ = rb.compare_profiles(dtm.D, X, X_sub, ~unc, dtm.vocab)
table.insert(0, "albums dropped", int(unc.sum()))
table.to_csv(out / "robust_uncertain_matches.csv")
print(f"uncertain matches: {unc.sum()} albums\n", table.round(3))

if args.skip_prediction:
    sys.exit()

raw = df[FEATURES].reset_index(drop=True)
G = data.genre_dummies(df["genres"])
groups = df["artist"].to_numpy()
for name, splits in [("artist", rb.artist_splits(groups, 5, 0)),
                     ("chronological", rb.chronological_split(df["pub_date"], 0.2))]:
    t0 = time.time()
    scores, info = rb.heldout_prediction_strict(dtm.D, raw, G, groups, dtm.vocab, splits)
    scores.to_csv(out / f"robust_heldout_{name}.csv", index=False)
    info.to_csv(out / f"robust_heldout_{name}_info.csv", index=False)
    print(f"{name}: {time.time() - t0:.0f}s\n", info)
    print(scores.groupby(["subset", "model"]).r2.mean().unstack(0).round(3))
