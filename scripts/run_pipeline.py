"""Run the full preprocessing + embedding pipeline and write outputs to data/processed/.

Usage:
    python scripts/run_pipeline.py [--download] [--keep-proper-nouns] [--min-df 100]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pfspot import data, pipeline  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="download pitchfork.db from GitHub if missing")
    ap.add_argument("--keep-proper-nouns", action="store_true")
    ap.add_argument("--min-df", type=int, default=100)
    args = ap.parse_args()

    if args.download:
        data.download_pitchfork_db()
    cfg = pipeline.PipelineConfig(min_df=args.min_df, drop_proper_nouns=not args.keep_proper_nouns)
    res = pipeline.run(cfg)
    pipeline.save(res)
    print(res.report.to_string(index=False))
    print(f"\nvocabulary: {len(res.dtm.vocab):,} words | significant word-feature pairs (q<0.05): "
          f"{int((res.emb.q < 0.05).to_numpy().sum()):,} raw, {int((res.emb_resid.q < 0.05).to_numpy().sum()):,} genre-residualised")
    print(f"outputs written to {data.PROCESSED_DIR}")


if __name__ == "__main__":
    main()
