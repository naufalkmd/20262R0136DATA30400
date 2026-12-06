"""Stage-2 (LambdaMART) feature-group ablation from cached signals, CPU only. Prints aggregates only.

    python -m src.ltr_feature_ablation      (about 7 minutes; writes outputs/metrics/ltr-feature-ablation.json)


Rebuilds the 30 features of the final run (05_final, run final-ltr) for the dev, out-of-fold and held-out queries
from cached candidates and scores (no model is run: a missing cache raises instead of recomputing), retrains the
ranker with each feature group removed (same parameters and rounds as final-ltr), and reports
 - held-out Recall@10 (2,000 queries) and the paired gained/lost counts against the full feature set,
 - 5-fold CV Recall@10 over the 18,000 training queries (dev + out-of-fold), fixed rounds.

load_signals() and build_matrices() are reused by other stage-2 feature experiments (src.gnn_category).
"""
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import numpy as np
from scipy.stats import binomtest
import torch

import src.dense as dense
from src.utils import save_metrics
from src.bm25_baseline import build_index, candidate_scores
from src.data import load_catalog, load_train, split_train_val
from src.ltr import FEATURES, extra_names, features, labels, train


def _no_compute(*a, **k):
    raise RuntimeError("cache missing: refusing to compute embeddings on the CPU")
dense.encode = _no_compute  # every embedding below must come from its cache

OUT = ROOT / "outputs"
RET = "dense-e5basev1-ft-r2-p3"
CE1 = "rerank-minilm-pointwise-" + RET
CE2 = "rerank-minilm12-pointwise-q260-" + RET
K, DEV_Q = 100, 1000
cfg = json.load(open(OUT / "metrics" / "final-ltr.json", encoding="utf-8"))["config"]
PARAMS, ROUNDS, NAMES = cfg["lgb_params"], cfg["rounds"], cfg["features"]
R_CACHE = dense.EMB_DIR / RET / "len512"
ZS_CACHE = dense.EMB_DIR / "intfloat__e5-base" / "len512"
t0 = time.time()


def ce_cache(run, split, cands=None):
    c = torch.load(OUT / "rerank_scores" / run / f"{split}_k{K}.pt")
    if cands is not None and c["items"] != [x[:K] for x in cands]:
        raise RuntimeError(f"{run}/{split}: cached candidates differ")
    return c


def load_signals() -> dict:
    """Cached candidates and signals for the dev, out-of-fold and held-out queries (no model is run).

    Out-of-fold queries are in fold order: ctx["rows"][n] is the position in train_all[DEV_Q:] of the n-th one, and
    ctx["oof_fold"][n] its fold."""
    catalog_list = load_catalog()
    catalog = {it["item_id"]: it for it in catalog_list}
    item_ids = [it["item_id"] for it in catalog_list]
    item_pos = {iid: n for n, iid in enumerate(item_ids)}
    train_all, val = split_train_val(load_train())
    dev = train_all[:DEV_Q]
    bm25 = build_index(catalog_list, 1.5, 0.75)
    doc_emb = torch.load(R_CACHE / "catalog.pt")
    zs_doc = torch.load(ZS_CACHE / "catalog.pt")

    signals, extra = {}, {}
    for split, qs in (("dev", dev), ("val", val)):
        c1 = ce_cache(CE1, split)
        cands = c1["items"]
        assert len(cands) == len(qs)
        q_emb = torch.load(R_CACHE / f"{split}_join.pt")
        e5 = dense.candidate_similarity(q_emb, doc_emb, cands, item_pos, K, "cpu")
        bm = candidate_scores(bm25, item_ids, qs, cands, K)
        signals[split] = (qs, cands, c1["scores"], e5, bm)
        zq = torch.load(ZS_CACHE / f"{split}_join.pt")
        rv = torch.load(R_CACHE / f"{split}_reviews.pt")
        sims = dense.candidate_similarity(rv, doc_emb, cands, item_pos, K, "cpu")
        extra[split] = {"e5_zeroshot": dense.candidate_similarity(zq, zs_doc, cands, item_pos, K, "cpu"),
                        "review_max": sims.max(dim=1).values, "review_mean": sims.mean(dim=1),
                        "review_min": sims.min(dim=1).values,
                        "ce2": ce_cache(CE2, split, cands)["scores"]}

    parts = [torch.load(p) for p in sorted((OUT / "oof" / RET).glob("fold*.pt"))]
    train_q = train_all[DEV_Q:]
    by_id = {x["query_id"]: n for n, x in enumerate(train_q)}
    rows = torch.tensor([by_id[i] for r in parts for i in r["query_ids"]])
    oof_fold = torch.tensor([f for f, r in enumerate(parts) for _ in r["query_ids"]])
    oq = [train_q[n] for n in rows.tolist()]
    oc = [cand for r in parts for cand in r["cands"]]
    joined = lambda name: torch.cat([r[name] for r in parts])
    signals["oof"] = (oq, oc, joined("ce"), joined("e5"), candidate_scores(bm25, item_ids, oq, oc, K))
    zq = torch.load(ZS_CACHE / "train_join.pt")[rows]
    extra["oof"] = {"e5_zeroshot": dense.candidate_similarity(zq, zs_doc, oc, item_pos, K, "cpu"),
                    **{n: joined(n) for n in ("review_max", "review_mean", "review_min", "ce2")}}
    return {"catalog": catalog, "item_ids": item_ids, "item_pos": item_pos, "train_all": train_all, "val": val,
            "rows": rows, "oof_fold": oof_fold, "signals": signals, "extra": extra}


def build_matrices(ctx: dict, check_names: bool = True) -> tuple[list[str], dict, dict]:
    """Feature matrices and labels per split; the signals in ctx["extra"] become extra columns (raw and z)."""
    signals, extra, catalog = ctx["signals"], ctx["extra"], ctx["catalog"]
    names = FEATURES + extra_names(extra["dev"])
    if check_names:
        assert names == NAMES, "feature order differs from final-ltr"
    X = {s: features(q, c, catalog, ce, e5, bm, extra[s]) for s, (q, c, ce, e5, bm) in signals.items()}
    y = {s: labels(signals[s][0], signals[s][1], K) for s in signals}
    print(f"features built: " + ", ".join(f"{s} {X[s].shape}" for s in X) + f" ({time.time() - t0:.0f}s)", flush=True)
    return names, X, y


def hits_at10(model, Xs, ys, keep):
    s = model.predict(Xs[:, keep]).reshape(-1, K)
    top = np.argsort(-s, axis=1, kind="stable")[:, :10]
    return np.take_along_axis(ys, top, axis=1).sum(axis=1)


def cv_recall(X_fit, y_fit, keep, names_kept) -> float:
    """5-fold CV Recall@10 over the fit queries (fixed rounds, fixed seed-42 query split)."""
    n_fit = len(y_fit) // K
    perm = np.random.RandomState(42).permutation(n_fit)
    rowsf = lambda qs: (qs[:, None] * K + np.arange(K)).ravel()
    cv_hits = 0
    for f in range(5):
        te = np.sort(perm[f::5]); tr = np.setdiff1d(np.arange(n_fit), te)
        mf = train(X_fit[rowsf(tr)][:, keep], y_fit[rowsf(tr)], K, PARAMS, ROUNDS, names_kept)
        cv_hits += hits_at10(mf, X_fit[rowsf(te)], y_fit[rowsf(te)].reshape(-1, K), keep).sum()
    return float(cv_hits / n_fit)


def main() -> None:
    ctx = load_signals()
    names, X, y = build_matrices(ctx)
    groups = {
        "all 30 features": [],
        "- BM25 (score, z, rank)": ["bm25", "bm25_z", "bm25_rank"],
        "- lexical overlap (title words, store name)": ["title_overlap", "store_in_reviews"],
        "- all lexical (BM25 + overlap)": ["bm25", "bm25_z", "bm25_rank", "title_overlap", "store_in_reviews"],
        "- metadata/length (7)": ["title_len", "desc_len", "feat_len", "has_desc", "has_feat", "review_len", "mean_rating"],
        "- zero-shot E5": ["e5_zeroshot", "e5_zeroshot_z"],
        "- per-review similarities": ["review_max", "review_max_z", "review_mean", "review_mean_z", "review_min", "review_min_z"],
        "- cross-encoders (both)": ["ce", "ce_z", "ce_rank", "ce_gap", "ce2", "ce2_z"],
        "- fine-tuned E5 scores": ["e5", "e5_z", "e5_rank", "e5_gap"],
    }
    X_fit = np.vstack([X["dev"], X["oof"]]); y_fit = np.concatenate([y["dev"], y["oof"]])
    n_fit = len(y_fit) // K
    yv = y["val"].reshape(-1, K)

    res, base_hits = {}, None
    for label, drop in groups.items():
        keep = [i for i, n in enumerate(names) if n not in drop]
        assert len(keep) == len(names) - len(drop), label
        kn = [names[i] for i in keep]
        m = train(X_fit[:, keep], y_fit, K, PARAMS, ROUNDS, kn)
        h = hits_at10(m, X["val"], yv, keep)
        if base_hits is None:
            base_hits = h
        g, l = int(((h == 1) & (base_hits == 0)).sum()), int(((h == 0) & (base_hits == 1)).sum())
        res[label] = {"val_recall@10": float(h.mean()), "gained_vs_all": g, "lost_vs_all": l,
                      "mcnemar_p": float(binomtest(g, g + l, 0.5).pvalue) if g + l else 1.0,
                      "cv18k_recall@10": cv_recall(X_fit, y_fit, keep, kn)}
        r = res[label]
        print(f"{label:46s} held-out {r['val_recall@10']:.4f} (+{r['gained_vs_all']}/-{r['lost_vs_all']})"
              f" | CV over {n_fit} training queries {r['cv18k_recall@10']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    save_metrics("ltr-feature-ablation", res, {"lgb_params": PARAMS, "rounds": ROUNDS, "trained_on": "1000 dev + 17000 out-of-fold queries",
                 "cv": "5 folds over the same 18000 queries, fixed rounds", "held_out": "2000 queries, exact McNemar vs all 30 features"})


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)[-1]
        print(f"error {type(e).__name__} at {Path(tb.filename).name}:{tb.lineno}")
        sys.exit(1)
