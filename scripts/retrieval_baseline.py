"""Ridge baseline for the contrastive encoder's retrieval task (same split as Noor's notebook)."""
import sys; sys.path.insert(0, sys.argv[1] + "/src")
import re, numpy as np, pandas as pd
from pfspot import data, preprocess, text
from pfspot.data import AUDIO_FEATURES as F
from pfspot.regularized import _ridge_svd_fit

pf, sp = data.load_pitchfork(), data.load_spotify()
df, _ = preprocess.merge_sources(pf, sp)
df["pub_date"] = pd.to_datetime(df["pub_date"]); df = df.sort_values("pub_date").reset_index(drop=True)
k = int(len(df) * 0.8); tr, te = df.iloc[:k], df.iloc[k:]
mu, sd = tr[F].mean(), tr[F].std()
Xtr, Xte = ((tr[F] - mu) / sd).to_numpy(), ((te[F] - mu) / sd).to_numpy()
dtm = text.build_doc_term(tr["content"], min_df=100, max_df=0.5)
dtm = dtm.subset(text.capitalization_ratio(tr["content"], dtm.vocab).to_numpy() <= 0.8)
w2i = {w: i for i, w in enumerate(dtm.vocab)}
Wtr = np.asarray(dtm.D.todense(), dtype=float)
Wte = np.zeros((len(te), len(w2i)))
for r, doc in enumerate(te["content"]):
    for tok in set(re.findall(text.TOKEN_PATTERN, str(doc).lower())):
        if tok in w2i: Wte[r, w2i[tok]] = 1
print(f"train {len(tr)}, test {len(te)}, vocab {len(w2i)} (Noor: 10663 / 2666 / 4847)")

def recall(pred, true, name):
    d = ((pred[:, None, :] - true[None, :, :]) ** 2).sum(-1)       # review x album distances
    rank = (d < d[np.arange(len(d)), np.arange(len(d))][:, None]).sum(1) + 1
    n = len(d)
    return {"model": name, "R@1": (rank <= 1).mean(), "R@5": (rank <= 5).mean(), "R@10": (rank <= 10).mean(),
            "median rank": float(np.median(rank)), "mean rank": rank.mean()}

rows = [{"model": "random (expected)", "R@1": 1 / len(te), "R@5": 5 / len(te), "R@10": 10 / len(te),
         "median rank": (len(te) + 1) / 2, "mean rank": (len(te) + 1) / 2},
        {"model": "contrastive encoder (Noor, reported)", "R@1": .0026, "R@5": .0158, "R@10": .0240,
         "median rank": 419, "mean rank": 644.3}]
mx, my = Wtr.mean(0), Xtr.mean(0)
# alpha chosen on the last 20% of the TRAINING period (chronological validation), never on test
kv = int(len(tr) * 0.8)
B = _ridge_svd_fit(Wtr[:kv] - Wtr[:kv].mean(0), Xtr[:kv] - Xtr[:kv].mean(0), alphas := np.logspace(0, 4, 9))
val = {a: ((Xtr[kv:] - ((Wtr[kv:] - Wtr[:kv].mean(0)) @ B[a] + Xtr[:kv].mean(0))) ** 2).mean() for a in alphas}
a = min(val, key=val.get); print("chosen alpha (chronological validation):", a)
Ba = _ridge_svd_fit(Wtr - mx, Xtr - my, [a])[a]
P = (Wte - mx) @ Ba + my
r2 = 1 - ((Xte - P) ** 2).sum(0) / ((Xte - Xte.mean(0)) ** 2).sum(0)
print("ridge test R^2 per feature:", dict(zip(F, r2.round(3))), "mean", r2.mean().round(3))
rows.append(recall(P, Xte, "ridge on words -> predicted features -> nearest album"))
print(pd.DataFrame(rows).set_index("model").round(4).to_string())
