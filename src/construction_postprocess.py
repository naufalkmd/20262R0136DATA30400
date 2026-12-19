"""Diagnostic: post-processing that uses the dataset's construction (report Section 5). Refuted on Kaggle; not used.

    python -m src.construction_postprocess          # dev tuning, held-out evaluation, test submission (about 1 min)

The task is a one-time restoration: the platform knows which reviews belong together, every review group is one
product, and no product answers two training queries. Two steps follow from that, and neither changes a model:

1. Exclusion of training answers: a product that answers a training query is removed from every test ranking.
2. One-to-one assignment (tested; used only if it beats exclusion alone on the dev queries): each product answers
   at most one test query, so the test queries compete for products. Each query's final scores become a probability
   over its candidates (softmax with temperature T); a minimum-cost bipartite matching (scipy's
   min_weight_full_bipartite_matching, cost -log p) assigns at most one query to each product, with a dummy
   "unassigned" option per query at cost C. The assigned product goes to rank 1; a product assigned to another
   query with probability at least D moves below this query's other candidates (D = 1.01: never).

T, C and D are chosen on the 1,000 dev queries; the 2,000 held-out queries are only measured. In both, the labelled
queries compete with all 19,858 test queries, as at test time, and the excluded products are the training answers
other than their own. Result (2026-12-19): exclusion raises held-out Recall@10 from 0.753 to 0.815, and no
assignment setting adds to it on dev; but on Kaggle the excluded submission scores 0.40396 against 0.775: test queries
share products with training queries, so the rule holds only within the training data. A diagnostic for the report
(Section 5); not part of run.sh, and its submission is not the final one. Reads the cached stage-2 ranking
(`outputs/stage1/<STAGE1_RUN>/`) and stage-3 scores (`outputs/rerank_scores/<STAGE3>/`) that 05_final and
06_long_context write. Prints aggregates only.
"""

import json
import os
from itertools import product as grid
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from src.data import load_test, load_train, save_predictions, split_train_val, write_submission
from src.rerank import _zscore
from src.utils import save_metrics, set_seed

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
STAGE3 = os.environ.get("STAGE3_RUN", "s3-modernbert-msmarco-top30-lce")
STAGE1_RUN = os.environ.get("STAGE1_RUN", "final-ltr")
RUN = STAGE3 + "-excl"
STUDENT_ID = os.environ.get("STUDENT_ID", "2024320084")
DEV_QUERIES = 1000
TOP_N = 30
EDGES = 50              # each query's best remaining candidates that the matching may assign
T_GRID = [0.25, 0.5, 1.0, 2.0]
C_GRID = [2.0, 4.0, 8.0, 1e6]   # cost of leaving a query unassigned: assign only if -log p < C (1e6: always assign)
D_GRID = [0.5, 0.7, 0.9, 1.01]  # demote a product assigned elsewhere with at least this probability (1.01: never)


def final_scores(split: str, w: float) -> dict:
    """The final pipeline's ranking of one split's queries with a score per candidate, best first: the top 30 by
    (1 - w) z(stage 2) + w z(stage 3), as 06_long_context ranks them, then ranks 31-100 in stage 2's order with
    scores below the top 30 (stage 2 standardised with the top 30's mean and spread)."""
    s1 = torch.load(OUT / "stage1" / STAGE1_RUN / f"{split}.pt")
    s3 = torch.load(OUT / "rerank_scores" / STAGE3 / f"{split}_top{TOP_N}.pt")
    order = s1["scores"].argsort(dim=1, descending=True, stable=True)
    ranked = [[c[j] for j in row] for c, row in zip(s1["cands"], order.tolist())]
    s2 = s1["scores"].gather(1, order).float()
    assert s3["items"] == [r[:TOP_N] for r in ranked], f"{split}: stage-3 scores belong to other candidates"
    top2, top3 = s2[:, :TOP_N], s3["scores"].float()
    fused = (1 - w) * _zscore(top2) + w * _zscore(top3)
    rest2 = (s2[:, TOP_N:] - top2.mean(1, keepdim=True)) / (top2.std(1, keepdim=True) + 1e-6)
    rest = (1 - w) * rest2 + w * _zscore(top3).min(1, keepdim=True).values
    rest = torch.minimum(rest, fused.min(1, keepdim=True).values - 1e-3)
    rest = rest - 1e-6 * torch.arange(rest.shape[1])           # keep stage 2's order among ranks 31-100
    scores = torch.cat([fused, rest], dim=1)
    o = scores.argsort(dim=1, descending=True, stable=True)
    return {"query_ids": s1["query_ids"], "cands": [[r[j] for j in row] for r, row in zip(ranked, o.tolist())],
            "scores": scores.gather(1, o)}


def exclude(cands: list[list[str]], scores: torch.Tensor, excluded: set[str]) -> tuple[list[list[str]], list[np.ndarray]]:
    kept_c, kept_s = [], []
    for c, s in zip(cands, scores.numpy()):
        keep = [j for j, i in enumerate(c) if i not in excluded]
        kept_c.append([c[j] for j in keep])
        kept_s.append(s[keep])
    return kept_c, kept_s


def assign(cands: list[list[str]], scores: list[np.ndarray], t: float,
           c_unassigned: float) -> list[tuple[str, float] | None]:
    """Minimum-cost matching of queries to products (at most one each), cost -log softmax(score / t) over the
    query's remaining candidates; a query may stay unassigned at cost c_unassigned. Returns (product, p) per query."""
    pid: dict[str, int] = {}
    rows, cols, costs = [], [], []
    n = len(cands)
    for q, (c, s) in enumerate(zip(cands, scores)):
        z = s[:EDGES] / t
        logp = z - (np.log(np.exp(z - z.max()).sum()) + z.max())
        for i, lp in zip(c[:EDGES], logp):
            rows.append(q); cols.append(pid.setdefault(i, len(pid))); costs.append(-lp + 1e-6)
    m = len(pid)
    rows += list(range(n)); cols += [m + q for q in range(n)]; costs += [c_unassigned] * n   # one dummy per query
    g = csr_matrix((costs, (rows, cols)), shape=(n, m + n))
    row_ind, col_ind = min_weight_full_bipartite_matching(g)
    match = np.empty(n, dtype=np.int64)
    match[row_ind] = col_ind
    items = {v: k for k, v in pid.items()}
    cost = {(r, cl): x for r, cl, x in zip(rows, cols, costs)}
    return [(items[j], float(np.exp(-cost[q, j]))) if j < m else None for q, j in enumerate(match)]


def rerank(cands: list[list[str]], assigned: list[tuple[str, float] | None], d: float) -> list[list[str]]:
    """Assigned product first; products assigned to another query with probability >= d after the others."""
    taken = {a[0]: q for q, a in enumerate(assigned) if a is not None and a[1] >= d}
    out = []
    for q, (c, a) in enumerate(zip(cands, assigned)):
        mine = a[0] if a is not None else None
        rest = [i for i in c if i != mine]
        rest = [i for i in rest if taken.get(i, q) == q] + [i for i in rest if taken.get(i, q) != q]
        out.append(([mine] if mine is not None else []) + rest)
    return out


def recall(ranked: list[list[str]], gold: list[str]) -> dict:
    n = len(gold)
    return {"recall@1": sum(r[:1] == [g] for r, g in zip(ranked, gold)) / n,
            "recall@10": sum(g in r[:10] for r, g in zip(ranked, gold)) / n}


def evaluate(lab: dict, test: dict, gold: list[str], excluded: set[str], settings) -> dict:
    """Recall of the labelled queries when they compete with the test queries, for each setting (t, c, d)."""
    cands, scores = exclude(lab["cands"] + test["cands"], torch.cat([lab["scores"], test["scores"]]), excluded)
    n = len(gold)
    out = {"model_only": recall(lab["cands"], gold), "exclusion_only": recall(cands[:n], gold)}
    cache = {}
    for t, c, d in settings:
        if (t, c) not in cache:
            cache[t, c] = assign(cands, scores, t, c)
        r = rerank(cands, cache[t, c], d)[:n]
        out[key(t, c, d)] = {**recall(r, gold),
            "assigned": sum(a is not None for a in cache[t, c][:n]) / n}
    return out


def key(t: float, c: float, d: float) -> str:
    return f"t{t:g}_c{c:g}_d{d:g}"


def main() -> None:
    set_seed(42)
    w = json.load(open(OUT / "metrics" / f"{STAGE3}.json", encoding="utf-8"))["config"]["w"]
    train = load_train()
    train_all, val = split_train_val(train)
    dev = train_all[:DEV_QUERIES]
    answers = {q["item_id"] for q in train}
    gold_of = {q["query_id"]: q["item_id"] for q in train}
    test = final_scores("test", w)
    lab = {split: final_scores(split, w) for split in ("dev", "val")}
    gold = {split: [gold_of[q] for q in lab[split]["query_ids"]] for split in lab}

    settings = list(grid(T_GRID, C_GRID, D_GRID))
    dev_res = evaluate(lab["dev"], test, gold["dev"], answers - set(gold["dev"]), settings)
    best = max((k for k in dev_res if k.startswith("t")), key=lambda k: (dev_res[k]["recall@10"], dev_res[k]["recall@1"]))
    t, c, d = next(s for s in settings if key(*s) == best)
    print(f"dev: model {dev_res['model_only']['recall@10']:.4f} | exclusion {dev_res['exclusion_only']['recall@10']:.4f}"
          f" | best {best} {dev_res[best]['recall@10']:.4f}")

    use_assign = dev_res[best]["recall@10"] > dev_res["exclusion_only"]["recall@10"]   # ties: the simpler method
    print("submission uses", f"exclusion + assignment ({best})" if use_assign else "exclusion alone")

    val_res = evaluate(lab["val"], test, gold["val"], answers - set(gold["val"]), [(t, c, d)])
    print("held-out:", {k: round(v["recall@10"], 4) for k, v in val_res.items()})

    def postprocess(cands, scores):
        return rerank(cands, assign(cands, scores, t, c), d) if use_assign else cands

    # held-out predictions of the chosen method, for the paired tests
    cands, scores = exclude(lab["val"]["cands"] + test["cands"], torch.cat([lab["val"]["scores"], test["scores"]]),
                            answers - set(gold["val"]))
    n = len(gold["val"])
    ranked = postprocess(cands, scores)[:n]
    config = {"stage3": STAGE3, "stage1": STAGE1_RUN, "w": w, "assignment": use_assign,
              "best_assignment_setting": {"t": t, "c_unassigned": c, "demote_threshold": d}, "edges": EDGES,
              "chosen_on": "1,000 dev queries competing with the 19,858 test queries",
              "method": "final pipeline + exclusion of training answers" + (" + one-to-one assignment" if use_assign else "")}
    save_predictions(OUT / "predictions" / f"{RUN}_val.json", dict(zip(lab["val"]["query_ids"], ranked)),
                     dict(zip(lab["val"]["query_ids"], gold["val"])), config)

    # test: all 20,000 training answers excluded
    cands, scores = exclude(test["cands"], test["scores"], answers)
    ranked = postprocess(cands, scores)
    short = sum(len(r) < 10 for r in ranked)   # fewer than 10 left: fill with the excluded ones, in the model's order
    ranked = [r + [i for i in orig if i not in r] for r, orig in zip(ranked, test["cands"])]
    test_order = [q["query_id"] for q in load_test()]
    row = {q: r[:10] for q, r in zip(test["query_ids"], ranked)}
    path = OUT / "submissions" / RUN / f"{STUDENT_ID}_final.csv"
    write_submission(path, test_order, [row[q] for q in test_order], config=config)
    chosen = best if use_assign else "exclusion_only"
    test_stats = {"min_candidates_left": min(len(r) for r in cands), "queries_filled_with_excluded": short}
    save_metrics(RUN, {"val_recall@10": val_res[chosen]["recall@10"], "val_recall@1": val_res[chosen]["recall@1"],
                       "dev": dev_res, "val": val_res, "test": test_stats}, config)
    print(f"held-out Recall@10 {val_res[chosen]['recall@10']:.4f}; wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
