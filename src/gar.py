"""Graph-based adaptive re-ranking (GAR; MacAvaney, Tonellotto and Macdonald, CIKM 2022) for stage 3. Aggregates only.

    python -m src.gar      (GPU, 175 W cap; about 1 hour: re-scores the dev and held-out top 30, then 20 more per query;
                            writes outputs/metrics/s3-modernbert-msmarco-top30-lce-gar.json and the held-out predictions)

Stage 3 normally re-scores stage 2's top 30. GAR spends a further budget on the corpus graph instead of the next ranks:
the products most similar to the ones the re-ranker currently scores highest, which may lie beyond rank 30 or outside
the retriever's 100 candidates. Rationale (clustering hypothesis): when the correct product is missed, it is often a
near-identical variant of a highly scored product, i.e. its graph neighbour.

- Corpus graph: 10 nearest neighbours of every product by the fine-tuned E5 (final retriever) product embeddings.
- Budget: the top 30 (as the final run), then ROUNDS rounds of BATCH products: in each, the unscored neighbours of the
  scored products, taken in order of the source product's stage-3 score (GAR's frontier). 30 + 20 = 50 pairs per
  query, the same budget as the top-50 ablation (next 20 ranks of stage 2), so the two compare at equal cost.
- Final order: (1 - w) z(stage 2) + w z(stage 3) over the scored products (as 06_long_context), w chosen on the 1,000
  dev queries; then the rest of stage 2's order. A product outside stage 2's 100 candidates has no stage-2 score and gets
  the query's lowest one (conservative).
- Also reports, on the same GPU, the plain top-30 run and the equal-budget control (stage 2's ranks 31-50, as the top-50
  ablation), with paired tests between the three.
"""
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import binomtest
from sentence_transformers import CrossEncoder

from src.data import load_catalog, load_train, product_text, save_predictions, split_train_val
from src.release import sha256
from src.rerank import ce_scores
from src.stage2 import blend, cached_stage3_scores, choose_weight, load_stage1, rank_report
from src.utils import save_metrics, set_seed
import src.dense as dense

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
MODEL_RUN = "s3-modernbert-msmarco-top30-lce"
RUN = MODEL_RUN + "-gar"
RETRIEVER = "dense-e5basev1-ft-r2-p3"
TOP_N, ROUNDS, BATCH, KNN = 30, 2, 10, 10
MAX_LEN, SCORE_BATCH, DEV_QUERIES = 1536, 16, 1000
W_GRID = [round(0.05 * i, 2) for i in range(21)]
t0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


def knn_graph(k: int) -> torch.Tensor:
    path = OUT / "gar" / f"knn{k}_{RETRIEVER}.pt"
    if path.exists():
        return torch.load(path)
    x = F.normalize(torch.load(dense.EMB_DIR / RETRIEVER / "len512" / "catalog.pt").float().cuda(), dim=1)
    nbr = []
    for s in range(0, len(x), 4096):
        sim = x[s:s + 4096] @ x.T
        sim[torch.arange(sim.shape[0]), torch.arange(s, s + sim.shape[0])] = -2.0
        nbr.append(sim.topk(k, dim=1).indices.cpu())
    nbr = torch.cat(nbr)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(nbr, path)
    return nbr


def main() -> None:
    set_seed(42)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(0.8)
    catalog = load_catalog()
    doc_text = {it["item_id"]: product_text(it) for it in catalog}
    item_ids = [it["item_id"] for it in catalog]
    item_pos = {iid: n for n, iid in enumerate(item_ids)}
    train_all, val = split_train_val(load_train())
    queries = {"dev": train_all[:DEV_QUERIES], "val": val}
    nbr = knn_graph(KNN)
    log(f"graph: {nbr.shape[0]} products x {KNN} neighbours")

    model_dir = OUT / "models" / MODEL_RUN / "final"
    stamp = f"{MODEL_RUN}:sha256:{sha256(model_dir / 'model.safetensors')[:16]}"
    model = None

    def get_model():
        nonlocal model
        if model is None:
            model = CrossEncoder(str(model_dir), max_length=MAX_LEN)
        return model

    S = {}
    for split, qs in queries.items():
        s = load_stage1(OUT / "stage1" / "final-ltr" / f"{split}.pt", TOP_N)
        by_id = {q["query_id"]: q for q in qs}
        s["queries"] = [by_id[i] for i in s["query_ids"]]
        s["gold"] = [q["item_id"] for q in s["queries"]]
        raw = torch.load(OUT / "stage1" / "final-ltr" / f"{split}.pt")
        s["s2_of"] = [dict(zip(c, sc.tolist())) for c, sc in zip(raw["cands"], raw["scores"].float())]
        s["s3_top"] = cached_stage3_scores(OUT / "rerank_scores" / MODEL_RUN / f"{split}_top{TOP_N}.pt", None, get_model,
                                           stamp, s["queries"], s["top"], doc_text, TOP_N, SCORE_BATCH)
        log(f"{split}: top {TOP_N} scored ({len(s['queries'])} queries)")
        # control at equal budget: stage 2's next ranks 31-50 (the top-50 ablation, on this GPU)
        n50 = TOP_N + ROUNDS * BATCH
        s["top50"] = [r[:n50] for r in s["ranked"]]
        s["s2_top50"] = torch.tensor([[s2[i] for i in t] for t, s2 in zip(s["top50"], s["s2_of"])])
        s["s3_top50"] = cached_stage3_scores(OUT / "rerank_scores" / MODEL_RUN / f"{split}_top{n50}.pt",
                                             OUT / "rerank_scores" / MODEL_RUN / f"{split}_top{TOP_N}.pt", get_model,
                                             stamp, s["queries"], s["top50"], doc_text, n50, SCORE_BATCH)
        log(f"{split}: top {n50} scored (control)")
        # GAR rounds
        pool = [list(t) for t in s["top"]]
        s3 = [row.tolist() for row in s["s3_top"]]
        added_from = {"ranks_31_100": 0, "outside_100": 0}
        cache = OUT / "gar" / f"{split}_rounds{ROUNDS}x{BATCH}_knn{KNN}.pt"
        if cache.exists() and torch.load(cache)["stamp"] == stamp:
            c = torch.load(cache); pool, s3 = c["pool"], c["s3"]
        else:
            for r in range(ROUNDS):
                new = []
                for n in range(len(pool)):
                    seen, picks = set(pool[n]), []
                    for j in np.argsort(-np.asarray(s3[n]), kind="stable"):
                        for nb in nbr[item_pos[pool[n][j]]].tolist():
                            iid = item_ids[nb]
                            if iid not in seen:
                                seen.add(iid); picks.append(iid)
                            if len(picks) == BATCH:
                                break
                        if len(picks) == BATCH:
                            break
                    for iid in s["ranked"][n]:      # fallback (rare): fill with stage 2's next ranks
                        if len(picks) == BATCH:
                            break
                        if iid not in seen:
                            seen.add(iid); picks.append(iid)
                    new.append(picks)
                sc = ce_scores(get_model(), s["queries"], new, doc_text, BATCH, SCORE_BATCH)
                for n in range(len(pool)):
                    pool[n] += new[n]; s3[n] += sc[n].tolist()
                log(f"{split}: GAR round {r + 1} scored")
            torch.save({"stamp": stamp, "pool": pool, "s3": s3}, cache)
        s["pool"], s["s3_pool"] = pool, torch.tensor(s3)
        s["s2_pool"] = torch.tensor([[s2.get(i, min(s2.values())) for i in p] for p, s2 in zip(pool, s["s2_of"])])
        S[split] = s

    def full(s, top_order):
        out = []
        for t, r in zip(top_order, s["ranked"]):
            placed = set(t)
            out.append(t + [i for i in r if i not in placed])
        return out

    res = {}
    hits = {}
    for name, (top_key, s2_key, s3_key) in {"top30": ("top", "top_scores", "s3_top"),
                                            "top50": ("top50", "s2_top50", "s3_top50"),
                                            "gar": ("pool", "s2_pool", "s3_pool")}.items():
        d, v = S["dev"], S["val"]
        w, curve = choose_weight(d[top_key], d[s2_key], d[s3_key], d["gold"], W_GRID)
        ranked = full(v, blend(v[top_key], v[s2_key], v[s3_key], w))
        rep = rank_report(ranked, v["gold"])
        hits[name] = np.array([g in r[:10] for g, r in zip(v["gold"], ranked)])
        linked = {q["item_id"] for q in train_all}
        res[name] = {"val_recall@10": rep["recall@10"], "val_recall@1": rep["recall@1"], "val_ndcg@10": rep["ndcg@10"],
                     "dev_recall@10": rank_report(full(d, blend(d[top_key], d[s2_key], d[s3_key], w)), d["gold"])["recall@10"],
                     "w": w, "dev_curve": curve,
                     "linked_share_top10": sum(i in linked for r in ranked for i in r[:10]) / (10 * len(ranked)),
                     "recall@10_without_linked": float(np.mean([g in [i for i in r if i not in linked][:10]
                                                                for g, r in zip(v["gold"], ranked)]))}
        log(f"{name}: held-out R@10 {rep['recall@10']:.4f}, R@1 {rep['recall@1']:.4f}, dev R@10 "
            f"{res[name]['dev_recall@10']:.4f}, w {w}, linked share {res[name]['linked_share_top10']:.3f}")
        save_predictions(OUT / "predictions" / f"{RUN if name == 'gar' else MODEL_RUN + '-pc-' + name}_val.json",
                         dict(zip(v["query_ids"], ranked)), dict(zip(v["query_ids"], v["gold"])),
                         {"method": name, "w": w, "rounds": ROUNDS, "batch": BATCH, "knn": KNN})
    g = int((hits["gar"] & ~hits["top30"]).sum()); l = int((~hits["gar"] & hits["top30"]).sum())
    v = S["val"]
    in_pool = lambda key: float(np.mean([gd in p for gd, p in zip(v["gold"], v[key])]))
    added = [p[TOP_N:] for p in v["pool"]]
    pair = lambda a, b: {"gained": int((hits[a] & ~hits[b]).sum()), "lost": int((~hits[a] & hits[b]).sum()),
                         "mcnemar_p": float(binomtest(int((hits[a] & ~hits[b]).sum()),
                                                      int((hits[a] ^ hits[b]).sum()), 0.5).pvalue) if (hits[a] ^ hits[b]).any() else 1.0}
    res["paired_gar_vs_top30"] = pair("gar", "top30")
    res["paired_top50_vs_top30"] = pair("top50", "top30")
    res["paired_gar_vs_top50"] = pair("gar", "top50")
    log("paired: " + ", ".join(f"{k} +{x['gained']}/-{x['lost']} p={x['mcnemar_p']:.3f}" for k, x in res.items() if k.startswith("paired")))
    res["pool"] = {"correct_in_top30": in_pool("top"), "correct_in_gar_pool": in_pool("pool"),
                   "correct_added_from_ranks_31_100": float(np.mean([gd in a and gd in s2 for gd, a, s2 in zip(v["gold"], added, v["s2_of"])])),
                   "correct_added_from_outside_100": float(np.mean([gd in a and gd not in s2 for gd, a, s2 in zip(v["gold"], added, v["s2_of"])])),
                   "added_outside_100_share": float(np.mean([i not in s2 for a, s2 in zip(added, v["s2_of"]) for i in a]))}
    log(f"GAR vs top30 on held-out: +{g}/-{l}, p={res['paired_gar_vs_top30']['mcnemar_p']:.3f} | pool: " +
        ", ".join(f"{k} {x:.4f}" for k, x in res["pool"].items()))
    save_metrics(RUN, res, {"model": MODEL_RUN, "stage2": "final-ltr", "top_n": TOP_N, "rounds": ROUNDS, "batch": BATCH,
                            "knn": KNN, "graph": f"{KNN}-NN by {RETRIEVER} product embeddings (cosine)",
                            "frontier": "neighbours of scored products in order of the source's stage-3 score",
                            "missing_stage2_score": "query's lowest stage-2 score", "w_chosen_on": "1000 dev queries",
                            "score_batch": SCORE_BATCH, "max_len": MAX_LEN})


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)[-1]
        print(f"error {type(e).__name__} at {Path(tb.filename).name}:{tb.lineno}")
        sys.exit(1)
