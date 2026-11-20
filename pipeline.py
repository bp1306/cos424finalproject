"""End-to-end pipeline used by ``scripts/run_pipeline.py`` (the notebook calls the same steps one by one)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import data, embedding, preprocess, text


@dataclass
class PipelineConfig:
    min_words: int = 100        # drop near-empty reviews
    min_df: int = 100           # a word must appear in >= this many reviews
    max_df: float = 0.5         # ... and in <= this share of reviews
    cap_threshold: float = 0.8  # words capitalised more often than this are treated as proper nouns
    drop_proper_nouns: bool = True
    standardize: str = "zscore"


@dataclass
class PipelineResult:
    df: pd.DataFrame
    report: pd.DataFrame
    X: pd.DataFrame
    X_resid: pd.DataFrame
    dtm: text.DocTermMatrix
    emb: embedding.WordEmbedding
    emb_resid: embedding.WordEmbedding


def run(cfg: PipelineConfig = PipelineConfig()) -> PipelineResult:
    pf = data.load_pitchfork()
    sp = data.load_spotify()
    df, rep = preprocess.merge_sources(pf, sp, min_words=cfg.min_words)

    X = preprocess.standardize(df, method=cfg.standardize)
    X_resid = preprocess.residualize(X, data.genre_dummies(df["genres"]))

    dtm = text.build_doc_term(df["content"], min_df=cfg.min_df, max_df=cfg.max_df)
    if cfg.drop_proper_nouns:
        cap = text.capitalization_ratio(df["content"], dtm.vocab)
        dtm = dtm.subset(cap.to_numpy() <= cfg.cap_threshold)

    emb = embedding.word_feature_embedding(dtm.D, X, dtm.vocab)
    emb_resid = embedding.word_feature_embedding(dtm.D, X_resid, dtm.vocab)
    return PipelineResult(df, rep.to_frame(), X, X_resid, dtm, emb, emb_resid)


def save(res: PipelineResult, out_dir=data.PROCESSED_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["reviewid", "artist", "title", "score", "best_new_music", "author", "pub_date",
            "genres", "primary_genre", "label", "release_year", "n_words"] + data.AUDIO_FEATURES
    res.df[cols].to_csv(out_dir / "albums_clean.csv", index=False)
    res.emb.long().to_csv(out_dir / "word_feature_embedding.csv", index=False)
    res.emb_resid.long().to_csv(out_dir / "word_feature_embedding_genre_resid.csv", index=False)
    res.report.to_csv(out_dir / "cleaning_funnel.csv", index=False)
