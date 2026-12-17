"""Contrastive (CLIP-style) encoder linking reviews to album audio features.

Architecture and loss follow Noor's original contrastive-encoder notebook (now Section 6 of final_analysis.ipynb):
  review tower: mean of 64-d word embeddings -> MLP -> 32-d, L2-normalised
  audio tower : 9 standardised features      -> MLP -> 32-d, L2-normalised
  loss        : symmetric InfoNCE (cross-entropy both ways), temperature 0.07

What this module adds for the final analysis:
  * a validation split for early stopping: the last 20 % (by date) of the TRAINING period,
    so the chronological test set is never used to choose the epoch;
  * several seeds, reported as mean ± sd;
  * nn.EmbeddingBag(mode="mean"), which computes exactly the per-review mean the original
    Python loop computed, but in one call (much faster).

The data split, vocabulary (train-only, min_df 100, max_df 0.5, proper nouns removed) and
feature standardisation (train mean / sd) are the original notebook's.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import text
from .data import AUDIO_FEATURES


@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    vocab: np.ndarray
    ids: dict            # name -> list of int arrays (word ids per review)
    X: dict              # name -> float32 array of standardised features


def make_split(df: pd.DataFrame, test_frac: float = 0.2, val_frac: float = 0.2) -> Split:
    d = df.assign(pub_date=pd.to_datetime(df["pub_date"])).sort_values("pub_date").reset_index(drop=True)
    k = int(len(d) * (1 - test_frac))
    trainval, test = d.iloc[:k], d.iloc[k:]
    kv = int(len(trainval) * (1 - val_frac))
    train, val = trainval.iloc[:kv], trainval.iloc[kv:]

    # vocabulary and scaling from the full training period (as in the original notebook)
    dtm = text.build_doc_term(trainval["content"], min_df=100, max_df=0.5)
    dtm = dtm.subset(text.capitalization_ratio(trainval["content"], dtm.vocab).to_numpy() <= 0.8)
    vocab = dtm.vocab
    w2i = {w: i for i, w in enumerate(vocab)}
    mu, sd = trainval[AUDIO_FEATURES].mean(), trainval[AUDIO_FEATURES].std()

    def to_ids(texts):
        return [np.array(sorted({w2i[t] for t in re.findall(text.TOKEN_PATTERN, str(s).lower()) if t in w2i}),
                         dtype=np.int64) for s in texts]

    parts = {"train": train, "val": val, "test": test}
    ids = {n: to_ids(p["content"]) for n, p in parts.items()}
    X = {n: ((p[AUDIO_FEATURES] - mu) / sd).to_numpy(np.float32).copy() for n, p in parts.items()}  # writable for torch
    return Split(train, val, test, vocab, ids, X)


def retrieval_metrics(sim: np.ndarray) -> dict:
    """sim[i, j] = similarity of review i to album j; the true album for review i is j = i."""
    true = sim[np.arange(len(sim)), np.arange(len(sim))][:, None]
    rank = (sim > true).sum(1) + 1
    return {"R@1": float((rank <= 1).mean()), "R@5": float((rank <= 5).mean()), "R@10": float((rank <= 10).mean()),
            "median rank": float(np.median(rank)), "mean rank": float(rank.mean())}


def train_encoder(split: Split, seed: int, max_epochs: int = 40, patience: int = 5, batch_size: int = 128,
                  lr: float = 1e-3, temperature: float = 0.07, word_dim: int = 64, hidden: int = 64, out: int = 32,
                  refit: bool = True):
    """Train one seed. The number of epochs is chosen by early stopping on validation median rank; with
    ``refit`` the model is then retrained from scratch on train + val for that many epochs and tested once.
    Returns (test metrics dict, per-epoch history, word vectors of the final model)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.set_num_threads(2)

    class Encoder(nn.Module):
        def __init__(self, V):
            super().__init__()
            self.word_embedding = nn.EmbeddingBag(V, word_dim, mode="mean")
            self.review_mlp = nn.Sequential(nn.Linear(word_dim, hidden), nn.ReLU(), nn.Linear(hidden, out))
            self.audio_mlp = nn.Sequential(nn.Linear(9, hidden), nn.ReLU(), nn.Linear(hidden, out))

        def encode_reviews(self, batch):
            flat = torch.as_tensor(np.concatenate(batch), dtype=torch.long)
            offsets = torch.as_tensor(np.r_[0, np.cumsum([len(b) for b in batch])[:-1]], dtype=torch.long)
            return F.normalize(self.review_mlp(self.word_embedding(flat, offsets)), dim=1)

        def encode_audio(self, a):
            return F.normalize(self.audio_mlp(a), dim=1)

    def run(train_names, n_epochs=None):
        """Train a fresh model on the given parts; early-stop on 'val' unless n_epochs is fixed."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        ids = sum((split.ids[n] for n in train_names), [])
        Xall = torch.as_tensor(np.concatenate([split.X[n] for n in train_names]))
        tr = [i for i, b in enumerate(ids) if len(b)]       # skip reviews with no vocabulary word
        model = Encoder(len(split.vocab))
        opt = torch.optim.Adam(model.parameters(), lr=lr)

        def evaluate(name):
            model.eval()
            with torch.no_grad():
                b = [x if len(x) else np.array([0]) for x in split.ids[name]]
                r = model.encode_reviews(b)
                a = model.encode_audio(torch.as_tensor(split.X[name]))
                return retrieval_metrics((r @ a.T).numpy())

        best, best_state, best_epoch, bad, hist = np.inf, None, 0, 0, []
        for epoch in range(1, (n_epochs or max_epochs) + 1):
            model.train()
            perm = rng.permutation(tr)
            tot, nb = 0.0, 0
            for st in range(0, len(perm), batch_size):
                idx = perm[st:st + batch_size]
                r = model.encode_reviews([ids[i] for i in idx])
                a = model.encode_audio(Xall[idx])
                logits = r @ a.T / temperature
                lab = torch.arange(len(idx))
                loss = (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab)) / 2
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item()
                nb += 1
            if n_epochs is None:
                v = evaluate("val")
                hist.append({"seed": seed, "epoch": epoch, "train_loss": tot / nb,
                             "val_median_rank": v["median rank"], "val_R@10": v["R@10"]})
                if v["median rank"] < best:
                    best, best_epoch, bad = v["median rank"], epoch, 0
                    best_state = {k: t.clone() for k, t in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= patience:
                        break
        if n_epochs is None:
            model.load_state_dict(best_state)
        return model, evaluate, best, best_epoch, hist

    # 1) choose the number of epochs on the validation period
    model, evaluate, best, best_epoch, hist = run(["train"])
    test_selection_model = evaluate("test")
    # 2) refit on the whole training period (train + val) for that many epochs, then test once
    if refit:
        model, evaluate, *_ = run(["train", "val"], n_epochs=best_epoch)
    test = evaluate("test")
    test.update({"seed": seed, "best_epoch": best_epoch, "epochs_run": len(hist), "val_median_rank": best,
                 "test_median_rank_before_refit": test_selection_model["median rank"]})
    with torch.no_grad():
        wv = F.normalize(model.review_mlp(model.word_embedding.weight), dim=1).numpy()
    return test, pd.DataFrame(hist), pd.DataFrame(wv, index=split.vocab)


def ridge_baseline(split: Split, alphas=np.logspace(0, 4, 9), refit: bool = True) -> dict:
    """Ridge from word indicators to features, alpha chosen on the validation period, then nearest-album retrieval.

    Same protocol as the encoder: choose on validation, refit on train + val, test once.
    """
    from .regularized import _ridge_svd_fit

    def dense(name):
        M = np.zeros((len(split.ids[name]), len(split.vocab)))
        for r, b in enumerate(split.ids[name]):
            M[r, b] = 1
        return M

    Wtr, Wva, Wte = dense("train"), dense("val"), dense("test")
    Xtr, Xva, Xte = split.X["train"], split.X["val"], split.X["test"]
    mw, mx = Wtr.mean(0), Xtr.mean(0)
    B = _ridge_svd_fit(Wtr - mw, Xtr - mx, alphas)
    val = {a: ((Xva - ((Wva - mw) @ B[a] + mx)) ** 2).mean() for a in alphas}
    a = min(val, key=val.get)
    if refit:
        Wtv, Xtv = np.vstack([Wtr, Wva]), np.vstack([Xtr, Xva])
        mw, mx = Wtv.mean(0), Xtv.mean(0)
        B = _ridge_svd_fit(Wtv - mw, Xtv - mx, [a])
    P = (Wte - mw) @ B[a] + mx
    d = -((P[:, None, :] - Xte[None, :, :]) ** 2).sum(-1)          # similarity = minus squared distance
    out = retrieval_metrics(d)
    out["alpha"] = float(a)
    return out


def train_original(split: Split, seed: int = 42, epochs: int = 10, batch_size: int = 128, lr: float = 1e-3,
                   temperature: float = 0.07):
    """Noor's original run: seed 42, 10 epochs on the whole training period (train + val), no validation.

    Same initialisation order and per-epoch ``torch.randperm`` shuffling as the original notebook, so it
    reproduces that notebook's training losses and test retrieval. Returns (test metrics, per-epoch losses,
    word vectors).
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    V = len(split.vocab)
    emb = nn.Embedding(V, 64)
    review_mlp = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32))
    audio_mlp = nn.Sequential(nn.Linear(9, 64), nn.ReLU(), nn.Linear(64, 32))
    params = list(emb.parameters()) + list(review_mlp.parameters()) + list(audio_mlp.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    ids = split.ids["train"] + split.ids["val"]
    Xtr = torch.as_tensor(np.concatenate([split.X["train"], split.X["val"]]))

    def enc_reviews(batch):
        return F.normalize(review_mlp(torch.stack([emb(torch.as_tensor(b, dtype=torch.long)).mean(0) for b in batch])), dim=1)

    losses = []
    for _ in range(epochs):
        perm = torch.randperm(len(ids))
        tot, nb = 0.0, 0
        for st in range(0, len(ids), batch_size):
            idx = perm[st:st + batch_size]
            r = enc_reviews([ids[i] for i in idx.tolist()])
            a = F.normalize(audio_mlp(Xtr[idx]), dim=1)
            logits = r @ a.T / temperature
            lab = torch.arange(logits.shape[0])
            loss = (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab)) / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        losses.append(tot / nb)
    with torch.no_grad():
        r = enc_reviews([b if len(b) else np.array([0]) for b in split.ids["test"]])
        a = F.normalize(audio_mlp(torch.as_tensor(split.X["test"])), dim=1)
        test = retrieval_metrics((r @ a.T).numpy())
        wv = F.normalize(review_mlp(emb.weight), dim=1).numpy()
    return test, losses, pd.DataFrame(wv, index=split.vocab)


def nearest_words(V: pd.DataFrame, word: str, k: int = 6) -> list[str]:
    """The k words whose encoder vectors have the highest cosine similarity with ``word``'s."""
    U = V.to_numpy() / np.linalg.norm(V.to_numpy(), axis=1, keepdims=True)
    sims = pd.Series(U @ U[V.index.get_loc(word)], index=V.index).drop(word)
    return list(sims.nlargest(k).index)
