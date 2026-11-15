"""pfspot: Pitchfork review text x Spotify audio features.

Modules
-------
data        Loading the raw Pitchfork SQLite DB and the Spotify feature CSV, and joining them.
preprocess  Data-quality filtering, feature standardisation, genre residualisation.
text        Turning review text into a binary document-term (word presence) matrix.
embedding   The word-feature "discrimination" embedding z_{w,j} and its diagnostics.
viz         Plotting helpers used by the analysis notebook.
"""

__version__ = "0.1.0"
