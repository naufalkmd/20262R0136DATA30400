"""Learned combination of ranking signals (learning to rank with LightGBM's LambdaRank).

One row per (query, candidate). Features are the stage scores (cross-encoder, e5, BM25) in several forms plus a
few cheap text features; the label is 1 for the correct product. Trained on queries whose scores come from models
that never saw them: the held-out dev queries, plus (optionally) the training queries scored by cross-fitted models
(04_crossfit). The full cross-encoder and e5 were fine-tuned on the training queries, so their own scores there are
over-confident.
"""

import math
import re

import lightgbm as lgb
import numpy as np
import torch

_WORD = re.compile(r"[a-z0-9]+")


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def _ranks(x: torch.Tensor) -> torch.Tensor:
    """Rank of each candidate within its query (0 = highest score)."""
    return x.argsort(dim=1, descending=True).argsort(dim=1).float()


def _z(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-6)


FEATURES = ["ce", "e5", "bm25", "ce_z", "e5_z", "bm25_z", "ce_rank", "e5_rank", "bm25_rank",
            "ce_gap", "e5_gap", "title_overlap", "store_in_reviews", "title_len", "desc_len", "feat_len",
            "has_desc", "has_feat", "review_len", "mean_rating"]


def features(queries: list[dict], cands: list[list[str]], catalog: dict[str, dict], ce: torch.Tensor,
             e5: torch.Tensor, bm25: torch.Tensor, extra: dict[str, torch.Tensor] | None = None) -> np.ndarray:
    """(num_queries * k, num features) float32 matrix, queries in order, candidates in retriever order.

    Columns: FEATURES, then for each `extra` signal (name -> (num_queries, k) tensor) its raw value and per-query
    z-score, in the order of `extra_names(extra)`."""
    n, k = ce.shape
    blocks = []
    for s in (ce, e5, bm25):
        blocks.append(s)
    for s in (ce, e5, bm25):
        blocks.append(_z(s))
    for s in (ce, e5, bm25):
        blocks.append(_ranks(s))
    blocks.append(ce.max(dim=1, keepdim=True).values - ce)   # distance to the query's best cross-encoder score
    blocks.append(e5.max(dim=1, keepdim=True).values - e5)
    score_feats = torch.stack(blocks, dim=2).reshape(n * k, -1).numpy()

    text_feats = np.zeros((n * k, 9), dtype=np.float32)
    row = 0
    for q, c in zip(queries, cands):
        reviews = " ".join(r.get("text") or "" for r in q["reviews"])
        review_words = _words(reviews)
        ratings = [r["rating"] for r in q["reviews"] if r.get("rating") is not None]
        review_len = math.log1p(len(reviews))
        mean_rating = float(np.mean(ratings)) if ratings else 0.0
        low = reviews.lower()
        for iid in c[:k]:
            it = catalog[iid]
            title = it.get("title") or ""
            tw = _words(title)
            store = (it.get("store") or "").strip().lower()
            text_feats[row] = [
                len(tw & review_words) / max(len(tw), 1),
                float(bool(store) and store in low),
                math.log1p(len(title)), math.log1p(len(it.get("description") or "")),
                math.log1p(len(it.get("features") or "")),
                float(bool(it.get("description"))), float(bool(it.get("features"))),
                review_len, mean_rating]
            row += 1
    parts = [score_feats, text_feats]
    for name, x in (extra or {}).items():
        parts.append(torch.stack([x, _z(x)], dim=2).reshape(n * k, 2).numpy())
    return np.hstack(parts).astype(np.float32)


def extra_names(extra: dict | None) -> list[str]:
    return [f"{name}{suffix}" for name in (extra or {}) for suffix in ("", "_z")]


def labels(queries: list[dict], cands: list[list[str]], k: int) -> np.ndarray:
    return np.array([float(i == q["item_id"]) for q, c in zip(queries, cands) for i in c[:k]], dtype=np.float32)


def rank_with(model: lgb.Booster, X: np.ndarray, cands: list[list[str]], k: int) -> list[list[str]]:
    """Order each query's k candidates by the model's score."""
    scores = model.predict(X).reshape(len(cands), k)
    order = np.argsort(-scores, axis=1, kind="stable")
    return [[c[j] for j in row] for c, row in zip(cands, order)]


def train(X: np.ndarray, y: np.ndarray, k: int, params: dict, rounds: int, names: list[str] | None = None) -> lgb.Booster:
    n = len(y) // k
    data = lgb.Dataset(X, y, group=[k] * n, feature_name=names or FEATURES)
    return lgb.train(params, data, num_boost_round=rounds)


def cv_rounds(X: np.ndarray, y: np.ndarray, k: int, params: dict, folds: int, max_rounds: int,
              seed: int, names: list[str] | None = None, X_add: np.ndarray | None = None,
              y_add: np.ndarray | None = None, repeats: int = 1, smooth: int = 1, curve: bool = False):
    """Pick the number of boosting rounds by query-grouped k-fold CV on Recall@10; returns (rounds, cv recall).

    `X_add`, `y_add` (optional): extra training queries added to every fold's training part and never scored, so
    the CV score stays a score on the queries of X alone (same folds, same seed, comparable with and without).
    `repeats` > 1 averages the per-round CV curve over that many different fold splits (seeds seed, seed + 1, ...),
    and an odd `smooth` > 1 averages it over a centred window of that many rounds, so that a lucky spike in a noisy
    curve does not choose the rounds; the returned recall is then the averaged curve's value. The defaults (one
    split, no smoothing) give exactly the earlier results. `curve`: also return the per-round curve (array)."""
    assert smooth >= 1 and smooth % 2 == 1, "smooth must be an odd number of rounds"
    n = len(y) // k
    rows = lambda qs: (qs[:, None] * k + np.arange(k)).ravel()
    hits = np.zeros(max_rounds)
    for rep in range(repeats):
        perm = np.random.RandomState(seed + rep).permutation(n)
        for f in range(folds):
            test_q = np.sort(perm[f::folds])
            train_q = np.setdiff1d(np.arange(n), test_q)
            Xf, yf = X[rows(train_q)], y[rows(train_q)]
            if X_add is not None:
                Xf, yf = np.vstack([Xf, X_add]), np.concatenate([yf, y_add])
            model = train(Xf, yf, k, params, max_rounds, names)
            Xt, yt = X[rows(test_q)], y[rows(test_q)].reshape(len(test_q), k)
            s = np.zeros(len(Xt))
            for r in range(1, max_rounds + 1):  # add one tree at a time: the score after r rounds
                s += model.predict(Xt, start_iteration=r - 1, num_iteration=1, raw_score=True)
                top10 = np.argsort(-s.reshape(len(test_q), k), axis=1)[:, :10]
                hits[r - 1] += np.take_along_axis(yt, top10, axis=1).sum()
    rec = hits / (n * repeats)
    if smooth > 1:  # centred moving average; the edges repeat the first / last value
        rec = np.convolve(np.pad(rec, smooth // 2, mode="edge"), np.ones(smooth) / smooth, mode="valid")
    best = int(rec.argmax()) + 1
    return (best, rec[best - 1], rec) if curve else (best, rec[best - 1])
