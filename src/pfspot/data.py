"""Data loading and joining.

Two raw sources (see README.md for how to obtain them):

* ``data/raw/pitchfork.db`` - the SQLite database from
  https://github.com/nolanbconaway/pitchfork-data (``pitchfork.db`` at the repo root).
  18,393 album reviews (Jan 1999 - Jan 2017) with full text, score, author,
  genres, labels and release years spread across several normalised tables.
  (Note: ``scrape/scrape.results.db`` in that repo is only the scraper's log
  of URLs - it contains no review text.)
* ``data/raw/spotify_pitchfork.csv`` - the Zenodo record 3603330 table: one row
  per Pitchfork review (1999-2019) with album-averaged Spotify audio features.
"""

from __future__ import annotations

import re
import sqlite3
import unicodedata
import urllib.request
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PITCHFORK_DB = RAW_DIR / "pitchfork.db"
SPOTIFY_CSV = RAW_DIR / "spotify_pitchfork.csv"

PITCHFORK_DB_URL = "https://github.com/nolanbconaway/pitchfork-data/raw/master/pitchfork.db"

#: Album-level Spotify audio features used in the analysis.
#: ``key`` is deliberately excluded: it is a categorical pitch class (0-11) and
#: the CSV stores its *album average*, which has no musical meaning.
AUDIO_FEATURES = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]


# --------------------------------------------------------------------------- #
# Download helper
# --------------------------------------------------------------------------- #
def download_pitchfork_db(dest: Path = PITCHFORK_DB, url: str = PITCHFORK_DB_URL) -> Path:
    """Download the Pitchfork SQLite DB (~84 MB) if it is not already present."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 10_000_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)
    with open(dest, "rb") as fh:
        if fh.read(15) != b"SQLite format 3":
            raise RuntimeError(f"{dest} is not a SQLite file - check the download URL.")
    return dest


# --------------------------------------------------------------------------- #
# Key normalisation (used to join the two sources)
# --------------------------------------------------------------------------- #
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def normalize_key(text: object) -> str:
    """Normalise an artist / album string for exact matching.

    Lower-cases, strips accents, unifies curly quotes, drops punctuation and
    collapses whitespace, e.g. ``"Tara Jane O’Neil"`` -> ``"tara jane oneil"``.
    """
    if not isinstance(text, str):
        return ""
    s = unicodedata.normalize("NFKD", text.translate(_QUOTES))
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9 ]+", "", s)
    return re.sub(r"\s+", " ", s).strip()


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def load_pitchfork(db_path: Path = PITCHFORK_DB) -> pd.DataFrame:
    """Load Pitchfork reviews as one row per ``reviewid``.

    Multi-valued attributes (genre, label, release year) are collapsed:
    ``genres`` is a ``|``-joined string of all genres, ``primary_genre`` the
    first listed genre (``"Unknown"`` when none), ``label`` the first label and
    ``release_year`` the earliest year.
    """
    with sqlite3.connect(db_path) as con:
        reviews = pd.read_sql("SELECT * FROM reviews", con)
        content = pd.read_sql("SELECT reviewid, content FROM content", con)
        genres = pd.read_sql("SELECT reviewid, genre FROM genres", con)
        labels = pd.read_sql("SELECT reviewid, label FROM labels", con)
        years = pd.read_sql("SELECT reviewid, year FROM years", con)

    # a handful of reviewids appear twice in `reviews` / `content` (scraper artefact)
    reviews = reviews.drop_duplicates("reviewid")
    content = content.drop_duplicates("reviewid")

    g = (
        genres.dropna()
        .drop_duplicates()
        .groupby("reviewid")["genre"]
        .agg(lambda s: "|".join(s))
        .rename("genres")
    )
    lab = labels.dropna().groupby("reviewid")["label"].first()
    yr = years.dropna().groupby("reviewid")["year"].min().rename("release_year")

    df = (
        reviews.merge(content, on="reviewid", how="left")
        .merge(g, on="reviewid", how="left")
        .merge(lab, on="reviewid", how="left")
        .merge(yr, on="reviewid", how="left")
    )
    df["genres"] = df["genres"].fillna("")
    df["primary_genre"] = df["genres"].str.split("|").str[0].replace("", "Unknown")
    df["n_genres"] = df["genres"].apply(lambda s: len(s.split("|")) if s else 0)
    df["pub_date"] = pd.to_datetime(df["pub_date"])
    df["content"] = df["content"].fillna("")
    df["n_words"] = df["content"].str.split().str.len()
    df["key"] = df["artist"].map(normalize_key) + "||" + df["title"].map(normalize_key)
    return df


def load_spotify(csv_path: Path = SPOTIFY_CSV) -> pd.DataFrame:
    """Load the Zenodo Pitchfork x Spotify feature table."""
    df = pd.read_csv(csv_path)
    df["reviewdate"] = pd.to_datetime(df["reviewdate"], format="%B %d %Y", errors="coerce")
    df["key"] = df["artist"].map(normalize_key) + "||" + df["album"].map(normalize_key)
    return df


def genre_dummies(genres: pd.Series) -> pd.DataFrame:
    """Multi-hot genre indicator matrix from a ``|``-joined genre column."""
    d = genres.str.get_dummies(sep="|")
    d["Unknown"] = (genres == "").astype(int)
    return d
