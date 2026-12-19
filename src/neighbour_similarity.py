"""Diagnostic: do test review groups resemble the training group of the same product? (report Section 5)

    python -m src.neighbour_similarity          # about 1 min; GPU optional

Removing training answers from the test rankings lowered Kaggle Recall@10 from 0.775 to 0.404, so many test queries
describe a product that also answers a training query. If two review groups of one product were alike, a test
query's most similar training query would point to its product (k-nearest-neighbour retrieval over the labelled
queries). This measures how often that happens, against a null: no two training queries share a product, so a
held-out query's most similar other training query is always a different product. Both the held-out and the test
queries are compared with the same bank (the 18,000 non-held-out training queries), in two spaces: the fine-tuned
E5 retriever's cached query embeddings (five reviews joined) and TF-IDF over the joined reviews (rare words such as
brand names). Result (2026-12-19): test queries exceed the null's upper quantiles only slightly more often than
held-out queries, so the shared products are almost invisible in the review text. Not part of run.sh. Prints
aggregates only.
"""

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from src.construction_postprocess import final_scores
from src.data import load_test, load_train, query_text, split_train_val
from src.utils import save_metrics, set_seed

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
RETRIEVER = "dense-e5basev1-ft-r2-p3"
STAGE3 = "s3-modernbert-msmarco-top30-lce"
DEV_QUERIES = 1000
QUANTILES = (0.5, 0.9, 0.99, 0.999)


def nearest_dense(split: str, bank: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    q = torch.load(OUT / "embeddings" / RETRIEVER / "len512" / f"{split}_join.pt").to(bank.device, bank.dtype)
    v, j = (q @ bank.T).float().max(1)
    return v.cpu().numpy(), j.cpu().numpy()


def nearest_sparse(q, bank) -> tuple[np.ndarray, np.ndarray]:
    s = (q @ bank.T).tocsr()
    best, arg = np.zeros(q.shape[0], np.float32), np.zeros(q.shape[0], np.int64)
    for i in range(q.shape[0]):
        lo, hi = s.indptr[i], s.indptr[i + 1]
        if hi > lo:
            k = lo + s.data[lo:hi].argmax()
            best[i], arg[i] = s.data[k], s.indices[k]
    return best, arg


def summary(sim: dict, arg: dict, bank_gold: list[str], top10: dict) -> dict:
    """Share of held-out / test queries above each quantile of the held-out (null) distribution, and how often the
    neighbour's product is in the final pipeline's top 10 above the null's 99th percentile."""
    out = {}
    for p in QUANTILES:
        t = float(np.quantile(sim["val"], p))
        row = {"threshold": t}
        for split in ("val", "test"):
            m = sim[split] > t
            nb_in10 = [bank_gold[arg[split][i]] in top10[split][i] for i in np.where(m)[0]]
            row[split] = {"share_above": float(m.mean()),
                          "neighbour_in_top10": float(np.mean(nb_in10)) if nb_in10 else None}
        out[f"q{p:g}"] = row
    return out


def main() -> None:
    set_seed(42)
    train = load_train()
    train_all, val = split_train_val(train)
    test = load_test()
    bank_gold = [q["item_id"] for q in train_all]          # dev (first 1,000) then the 17,000 training queries
    w = json.load(open(OUT / "metrics" / f"{STAGE3}.json", encoding="utf-8"))["config"]["w"]
    ranked = {s: final_scores(s, w) for s in ("val", "test")}
    for s, qs in (("val", val), ("test", test)):
        assert ranked[s]["query_ids"] == [q["query_id"] for q in qs], f"{s}: query order differs"
    top10 = {s: [c[:10] for c in ranked[s]["cands"]] for s in ranked}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    emb = OUT / "embeddings" / RETRIEVER / "len512"
    bank = torch.cat([torch.load(emb / "dev_join.pt"), torch.load(emb / "train_join.pt")]).to(device).float()
    assert bank.shape[0] == len(bank_gold)
    dense = {s: nearest_dense(s, bank) for s in ("val", "test")}

    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2, max_df=0.5, dtype=np.float32)
    vec.fit([query_text(q) for q in train + test])
    b = vec.transform([query_text(q) for q in train_all])
    sparse = {s: nearest_sparse(vec.transform([query_text(q) for q in qs]), b) for s, qs in (("val", val), ("test", test))}

    metrics = {}
    for name, res in (("e5_finetuned", dense), ("tfidf", sparse)):
        metrics[name] = summary({s: r[0] for s, r in res.items()}, {s: r[1] for s, r in res.items()}, bank_gold, top10)
        q9 = metrics[name]["q0.9"]
        print(f"{name}: above the null's 90th percentile: held-out {q9['val']['share_above']:.3f}, "
              f"test {q9['test']['share_above']:.3f}")
    config = {"bank": "18,000 non-held-out training queries", "null": "2,000 held-out queries",
              "test_queries": len(test), "retriever": RETRIEVER, "final_ranking": STAGE3, "w": w,
              "tfidf": {"stop_words": "english", "sublinear_tf": True, "min_df": 2, "max_df": 0.5}}
    save_metrics("neighbour-similarity", metrics, config)


if __name__ == "__main__":
    main()
