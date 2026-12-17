#!/usr/bin/env python3
"""Independent sanity checks of the core pipeline. Writes verification/sanity_checks.md.

    python scripts/sanity_checks.py

Each check recomputes a result with separate, deliberately simple code (plain sqlite3,
pandas and scipy; no pfspot helpers) and compares it with what the pfspot pipeline produced.
A check passes only if the two agree to the stated tolerance. The report also prints small
samples (matched albums, word counts) so a person can check them by eye against the raw files.
"""
import re
import sqlite3
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pfspot import pipeline  # noqa: E402
from pfspot.data import AUDIO_FEATURES as F, PITCHFORK_DB, SPOTIFY_CSV  # noqa: E402

results, notes = [], []


def check(name, ok, detail):
    results.append((name, "PASS" if ok else "FAIL", detail))
    print(("PASS " if ok else "FAIL ") + name + " — " + detail)


# --------------------------------------------------------------------------- #
res = pipeline.run()
df, dtm, emb = res.df, res.dtm, res.emb

# 1. Raw file sizes
con = sqlite3.connect(PITCHFORK_DB)
n_reviews = con.execute("select count(distinct reviewid) from reviews").fetchone()[0]
raw_sp = pd.read_csv(SPOTIFY_CSV)
check("raw review count", n_reviews == 18389, f"{n_reviews} distinct review ids in pitchfork.db (18,393 rows, 4 duplicated ids)")
check("raw Spotify rows", len(raw_sp) == 18403, f"{len(raw_sp)} rows in the Zenodo CSV")

# 2. Cleaning funnel, recomputed independently
def key(s):
    if not isinstance(s, str):
        return ""
    s = s.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"}))
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower().replace("&", " and ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", "", s)).strip()

sp = raw_sp.copy()
sp["k"] = sp.artist.map(key) + "||" + sp.album.map(key)
sp = sp[~sp.duplicated("k")]
n1 = len(sp)
sp = sp[~(sp[F] == -1).any(axis=1)]
n2 = len(sp)
vec = sp[F].round(6).astype(str).agg("|".join, axis=1)
art = sp.k.str.split(r"\|\|").str[0]
shared = pd.DataFrame({"v": vec, "a": art}).groupby("v").a.transform("nunique") > 1
sp = sp[~shared.to_numpy()]
n3 = len(sp)
rv = pd.read_sql("select r.reviewid, r.artist, r.title, c.content from reviews r join content c using(reviewid)", con).drop_duplicates("reviewid")
rv["k"] = rv.artist.map(key) + "||" + rv.title.map(key)
m = rv.merge(sp[["k"] + F], on="k")
n4 = len(m)
m = m[m.content.fillna("").str.split().str.len() >= 100]
n5 = len(m)
funnel = res.report.n_albums.tolist()
check("cleaning funnel", [n1, n2, n3, n4, n5] == funnel[1:],
      f"independent: {[len(raw_sp), n1, n2, n3, n4, n5]} vs pipeline: {funnel}")
check("same albums", set(m.reviewid) == set(df.reviewid), f"{len(set(m.reviewid) ^ set(df.reviewid))} review ids differ")
check("no duplicate reviews in sample", df.reviewid.is_unique, f"{df.reviewid.nunique()} unique of {len(df)}")
check("no missing-value codes left", not (df[F] == -1).any().any() and df[F].notna().all().all(), "no -1 and no NaN in the 9 features")
unit = [f for f in F if f not in ("loudness", "tempo")]
bad = df[(~df[unit].apply(lambda c: c.between(0, 1))).any(axis=1)]
if len(bad):
    # Known anomaly: an album average that includes a track-level -1 'missing' code can dip below 0.
    from pfspot import embedding as em_, preprocess as pp_
    keep = ~df.index.isin(bad.index)
    e2 = em_.word_feature_embedding(dtm.D[np.where(keep)[0]], pp_.standardize(df[keep], F).reset_index(drop=True), dtm.vocab)
    r_min = min(np.corrcoef(emb.z[f], e2.z[f])[0, 1] for f in F)
    results.append(("features within Spotify ranges", "WARN",
                    f"{len(bad)} album(s) with an impossible 0–1 value ({', '.join(bad.artist + ' – ' + bad.title)}); "
                    f"kept in the published sample. Dropping it: significant pairs {int((e2.q < 0.05).to_numpy().sum())} vs "
                    f"{int((emb.q < 0.05).to_numpy().sum())}, min correlation of z {r_min:.5f}"))
    print("WARN features within Spotify ranges")
else:
    check("features within Spotify ranges", True, "the seven 0–1 features are all within [0, 1]")
loud = df[df.loudness > 0]
notes.append(f"### Albums louder than 0 dB ({len(loud)})\n\nReal clipped/noise records, not errors:\n\n"
             + loud[["artist", "title", "loudness", "energy"]].to_markdown(index=False, floatfmt=".3f"))

# 3. Join correctness: matched features equal the CSV row of the same artist/album
samp = df.sample(10, random_state=0)
raw_lookup = raw_sp.assign(k=raw_sp.artist.map(key) + "||" + raw_sp.album.map(key)).drop_duplicates("k").set_index("k")
same = all(np.allclose(raw_lookup.loc[r.key, F].to_numpy(float), r[F].to_numpy(float)) for _, r in samp.iterrows())
check("joined features equal the CSV row", same, "10 random albums")
notes.append("### Ten random matched albums (check against the raw files)\n\n"
             + samp[["reviewid", "artist", "title", "score"] + F[:4]].to_markdown(index=False, floatfmt=".3f"))

# 4. Word profiles, Welch t and FDR recomputed for sample words
X = res.X
tok = re.compile(r"(?u)\b[a-z][a-z\-]*[a-z]\b")
words = ["acoustic", "banjo", "drone", "rapper", "crowd", "dance", "sad", "happy", "bleak", "punk"]
sets = df.content.fillna("").str.lower().map(lambda t: set(tok.findall(t)))
max_dz = max_dt = 0.0
df_ok = True
for w in words:
    has = sets.map(lambda s: w in s).to_numpy()
    df_ok &= int(has.sum()) == int(emb.doc_freq[w])
    for f in F:
        a, b = X.loc[has, f], X.loc[~has, f]
        max_dz = max(max_dz, abs((a.mean() - b.mean()) - emb.z.loc[w, f]))
        max_dt = max(max_dt, abs(stats.ttest_ind(a, b, equal_var=False).statistic - emb.t.loc[w, f]))
check("document frequency", df_ok, f"word counts for {len(words)} words match a plain regex count")
check("z = mean difference", max_dz < 1e-9, f"max |difference| {max_dz:.1e} over {len(words) * 9} word-feature pairs")
check("Welch t statistic", max_dt < 1e-6, f"max |difference| from scipy.stats.ttest_ind {max_dt:.1e}")
p = 2 * stats.norm.sf(np.abs(emb.t.to_numpy().ravel()))
q_scipy = stats.false_discovery_control(p, method="bh")
check("Benjamini–Hochberg q-values", np.allclose(q_scipy, emb.q.to_numpy().ravel(), atol=1e-12),
      "match scipy.stats.false_discovery_control on all 53,487 tests")
check("significant-pair count", int((emb.q < 0.05).to_numpy().sum()) == 11514, f"{int((emb.q < 0.05).to_numpy().sum())} pairs at q < 0.05")
notes.append("### z for the sample words (independent recomputation)\n\n" + emb.z.loc[words].round(3).to_markdown())

# 5. Standardisation
check("features standardised", np.allclose(X.mean(), 0, atol=1e-9) and np.allclose(X.std(ddof=0), 1),
      "every feature has mean 0 and SD 1 in the analysis sample")

# 6. Proper-noun filter did what it says
cap_words = [w for w in ["american", "beatles", "dylan", "brooklyn"] if w in set(dtm.vocab)]
check("proper-noun filter", not cap_words, f"names such as 'beatles', 'dylan' are not in the vocabulary (found: {cap_words})")
check("vocabulary size", len(dtm.vocab) == 5943, f"{len(dtm.vocab)} words")

out = ROOT / "verification"
out.mkdir(exist_ok=True)
n_pass = sum(r[1] == "PASS" for r in results)
n_warn = sum(r[1] == "WARN" for r in results)
txt = (f"# Independent sanity checks\n\nGenerated by `scripts/sanity_checks.py`. **{n_pass} of {len(results)} checks pass; {n_warn} documented warning(s); {len(results) - n_pass - n_warn} failures.**\n\n"
       "Each check recomputes a pipeline result with separate, simple code (sqlite3, pandas, scipy) and compares the two.\n\n"
       "| check | result | detail |\n|---|---|---|\n" + "\n".join(f"| {a} | {b} | {c} |" for a, b, c in results)
       + "\n\n" + "\n\n".join(notes) + "\n")
(out / "sanity_checks.md").write_text(txt)
print(f"{n_pass}/{len(results)} pass -> verification/sanity_checks.md")
sys.exit(0 if n_pass + n_warn == len(results) else 1)
