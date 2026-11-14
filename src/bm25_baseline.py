"""BM25 baseline: the five reviews joined as one query, against title + store + features + description.

Usage (from the project root, in the `ml` env):
    python -m src.bm25_baseline                      # validation Recall@10 / @100 only (GPU if available)
    python -m src.bm25_baseline --submit --student-id 2024320084
    python -m src.bm25_baseline --device cpu         # force the CPU (bm25s) scorer

Prints aggregates only (scores, counts, timings), never dataset text.
"""

import argparse
import sys
import time
import traceback
from pathlib import Path

import bm25s

from src.data import (load_catalog, load_test, load_train, product_text, query_text, save_predictions,
                      split_train_val, write_submission)
from src.utils import recall_at_k, set_seed

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def build_index(catalog: list[dict], k1: float, b: float) -> bm25s.BM25:
    corpus_tokens = bm25s.tokenize([product_text(it) for it in catalog], stopwords="en", show_progress=False)
    retriever = bm25s.BM25(k1=k1, b=b)
    retriever.index(corpus_tokens, show_progress=False)
    return retriever


def search(retriever: bm25s.BM25, item_ids: list[str], queries: list[dict], k: int) -> list[list[str]]:
    query_tokens = bm25s.tokenize([query_text(q) for q in queries], stopwords="en", show_progress=False)
    doc_idx, _ = retriever.retrieve(query_tokens, k=k, show_progress=False, n_threads=-1)
    return [[item_ids[j] for j in row] for row in doc_idx]


def _cuda_batches(retriever: bm25s.BM25, queries: list[dict], batch_size: int, device: str = "cuda"):
    """Yield (start, docs x batch BM25 score matrix) on the GPU: the (docs x vocab) BM25 matrix times query term
    counts. Same scores as bm25s's own retrieval."""
    import numpy as np
    import scipy.sparse as sp
    import torch

    s = retriever.scores
    vocab = retriever.vocab_dict
    n_docs, n_vocab = s["num_docs"], len(s["indptr"]) - 1  # bm25s's vocab also holds an empty token with no column
    doc_term = sp.csc_matrix((s["data"], s["indices"], s["indptr"]), shape=(n_docs, n_vocab)).tocsr()
    doc_term = torch.sparse_csr_tensor(
        torch.from_numpy(doc_term.indptr.astype(np.int64)), torch.from_numpy(doc_term.indices.astype(np.int64)),
        torch.from_numpy(doc_term.data.astype(np.float32)), size=(n_docs, n_vocab), device=device)

    tokens = bm25s.tokenize([query_text(q) for q in queries], stopwords="en", show_progress=False, return_ids=False)
    for start in range(0, len(tokens), batch_size):
        batch = tokens[start:start + batch_size]
        qt = torch.zeros(n_vocab, len(batch), device=device)  # vocab x batch query term counts
        for col, toks in enumerate(batch):
            ids = [vocab[t] for t in toks if vocab.get(t, n_vocab) < n_vocab]
            if ids:
                qt[:, col].index_add_(0, torch.tensor(ids, device=device), torch.ones(len(ids), device=device))
        yield start, torch.sparse.mm(doc_term, qt)


def search_cuda(retriever: bm25s.BM25, item_ids: list[str], queries: list[dict], k: int,
                batch_size: int = 1024) -> list[list[str]]:
    """Same ranking as `search`, computed on the GPU."""
    ranked = []
    for _, scores in _cuda_batches(retriever, queries, batch_size):
        top = scores.topk(k, dim=0).indices.T.cpu().numpy()
        ranked += [[item_ids[j] for j in row] for row in top]
    return ranked


def candidate_scores(retriever: bm25s.BM25, item_ids: list[str], queries: list[dict], cands: list[list[str]],
                     k: int):
    """BM25 score of each query's first k candidates (from any retriever): a (num_queries, k) float tensor.

    Computed on the CPU over the candidates only, so results are identical run to run (a sparse matrix product on
    the GPU sums in a varying order, changing scores by ~1e-4, enough to change LightGBM's splits downstream)."""
    import numpy as np
    import scipy.sparse as sp
    import torch

    s = retriever.scores
    vocab = retriever.vocab_dict
    n_docs, n_vocab = s["num_docs"], len(s["indptr"]) - 1
    doc_term = sp.csc_matrix((s["data"], s["indices"], s["indptr"]), shape=(n_docs, n_vocab)).tocsr()
    pos = {iid: n for n, iid in enumerate(item_ids)}
    tokens = bm25s.tokenize([query_text(q) for q in queries], stopwords="en", show_progress=False, return_ids=False)
    out = np.zeros((len(queries), k), dtype=np.float32)
    for row, (toks, c) in enumerate(zip(tokens, cands)):
        ids = [vocab[t] for t in toks if vocab.get(t, n_vocab) < n_vocab]
        if not ids:
            continue
        counts = np.bincount(ids, minlength=n_vocab).astype(np.float64)   # query term counts
        out[row] = doc_term[[pos[i] for i in c[:k]]] @ counts               # k candidate scores
    return torch.from_numpy(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--k1", type=float, default=1.5)
    p.add_argument("--b", type=float, default=0.75)
    p.add_argument("--submit", action="store_true", help="also rank the test queries and write a submission CSV")
    p.add_argument("--student-id", default="studentID")
    p.add_argument("--device", choices=["cpu", "cuda"], default=None,
                   help="where to score queries (default: cuda if available, else cpu)")
    args = p.parse_args()
    if args.device is None:
        import torch
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    run = search_cuda if args.device == "cuda" else search

    set_seed(42)
    t0 = time.time()
    catalog = load_catalog()
    item_ids = [it["item_id"] for it in catalog]
    _, val = split_train_val(load_train())
    print(f"catalog={len(catalog)} val_queries={len(val)}")

    retriever = build_index(catalog, args.k1, args.b)
    print(f"index built in {time.time() - t0:.1f}s")

    t1 = time.time()
    ranked = run(retriever, item_ids, val, k=100)
    preds = {q["query_id"]: r for q, r in zip(val, ranked)}
    gold = {q["query_id"]: q["item_id"] for q in val}
    print(f"val Recall@10={recall_at_k(preds, gold, 10):.4f}  Recall@100={recall_at_k(preds, gold, 100):.4f}"
          f"  (k1={args.k1}, b={args.b}, {args.device}, {time.time() - t1:.1f}s)")
    save_predictions(OUTPUT_DIR / "predictions" / "bm25_val.json", preds, gold, vars(args))

    if args.submit:
        test = load_test()
        ranked = run(retriever, item_ids, test, k=10)
        out = OUTPUT_DIR / f"{args.student_id}_final.csv"
        write_submission(out, [q["query_id"] for q in test], ranked)
        print(f"wrote {len(test)} rows to {out.relative_to(OUTPUT_DIR.parent)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # report where it failed, without echoing any data
        frame = traceback.extract_tb(e.__traceback__)[-1]
        print(f"ERROR {type(e).__name__} at {Path(frame.filename).name}:{frame.lineno}", file=sys.stderr)
        sys.exit(1)
