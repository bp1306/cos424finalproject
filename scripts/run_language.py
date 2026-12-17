#!/usr/bin/env python3
"""Language-model word vectors for the musical-vs-linguistic comparison (~25 min on CPU).

1. Score Qwen3-Embedding-0.6B under three input formats, and GloVe, on SimLex-999 and WordSim-353.
2. Choose the Qwen3 format with the best mean Spearman correlation with human ratings.
3. Embed the analysis vocabulary with that format and with GloVe.

Writes data/processed/language_benchmark.csv, language_qwen3.parquet, language_glove.parquet.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from pfspot import data, language as lg, pipeline  # noqa: E402

out = data.PROCESSED_DIR
bench = lg.load_benchmarks()
bwords = sorted(set(pd.concat([b.w1 for b in bench.values()] + [b.w2 for b in bench.values()])))
t0 = time.time()
import torch  # noqa: E402
qwen = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cpu", model_kwargs={"dtype": torch.float32})
glove = SentenceTransformer("sentence-transformers/average_word_embeddings_glove.6B.300d", device="cpu")
embs = {f"Qwen3 ({f})": lg.encode_qwen(bwords, f, qwen) for f in lg.QWEN_FORMATS}
embs["GloVe 6B-300d"] = lg.glove_vectors(bwords, glove)
scores = lg.benchmark_scores(embs, bench)
scores.to_csv(out / "language_benchmark.csv", index=False)
print(scores.round(3).to_string(), f"\n({time.time() - t0:.0f}s)", flush=True)

q = scores[scores.embedding.str.startswith("Qwen3")].groupby("embedding").spearman.mean()
best = q.idxmax().split("(")[1].rstrip(")")
print("chosen Qwen3 format:", best, flush=True)

vocab = pipeline.run().dtm.vocab
t0 = time.time()
E = lg.encode_qwen(vocab, best, qwen)
E.attrs["format"] = best
E.to_parquet(out / "language_qwen3.parquet")
lg.glove_vectors(vocab, glove).to_parquet(out / "language_glove.parquet")
pd.Series({"qwen3_format": best}).to_csv(out / "language_choice.csv")
print(f"vocabulary embedded ({len(vocab)} words, {time.time() - t0:.0f}s)")
