#!/usr/bin/env python3
"""Contrastive encoder over several seeds with a validation split (~15-25 min on CPU).

Writes data/processed/contrastive_runs.csv (test metrics per seed + ridge baseline),
contrastive_history.csv (per-epoch loss and validation rank) and
contrastive_word_vectors.parquet (word vectors per seed, for the method-agreement matrix).

    python scripts/run_contrastive.py [--seeds 0 1 2 3 4]
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from pfspot import contrastive as ce, data, preprocess as pp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
args = ap.parse_args()

df, _ = pp.merge_sources(data.load_pitchfork(), data.load_spotify(), min_words=100)
split = ce.make_split(df)
print(f"train {len(split.train)}, val {len(split.val)}, test {len(split.test)}, vocab {len(split.vocab)}")

rows, hist, wvs = [], [], []
for s in args.seeds:
    t0 = time.time()
    m, h, wv = ce.train_encoder(split, seed=s)
    m["model"] = "contrastive encoder"
    rows.append(m)
    hist.append(h)
    wvs.append(wv.assign(seed=s))
    print(f"seed {s}: {m} ({time.time() - t0:.0f}s)", flush=True)
b = ce.ridge_baseline(split)
b["model"] = "ridge on words"
rows.append(b)
print("ridge:", b)
n = len(split.test)
rows.append({"model": "random (expected)", "R@1": 1 / n, "R@5": 5 / n, "R@10": 10 / n, "median rank": (n + 1) / 2, "mean rank": (n + 1) / 2})
out = data.PROCESSED_DIR
pd.DataFrame(rows).to_csv(out / "contrastive_runs.csv", index=False)
pd.concat(hist).to_csv(out / "contrastive_history.csv", index=False)
pd.concat(wvs).rename(columns=str).to_parquet(out / "contrastive_word_vectors.parquet")
