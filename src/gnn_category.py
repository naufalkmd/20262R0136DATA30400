"""Category information from a graph neural network as a stage-2 (LambdaMART) feature. GPU if available; aggregates only.

    python -m src.gnn_category [--oracle-query]   (a few minutes on the GPU, about 2 hours on the CPU; writes outputs/metrics/gnn-category.json,
                                       caches under outputs/gnn_category/)

Tests the task's suggestion to use the category labels and hierarchy as auxiliary information (GNNs), inside the
stage the report's feature ablation measures (Table 1):

1. Product graph: the 50,000 catalog products, each linked to its 10 nearest neighbours by zero-shot E5 embedding
   (symmetrised). Zero-shot embeddings and a label-free graph keep the node inputs untouched by our training labels.
2. Product categories by semi-supervised node classification (Kipf & Welling 2017): the 18,000 products that answer a
   training query carry their leaf category (500 classes); held-out answers stay unlabelled, like test answers.
   Variants: MLP (node features only, no graph), 2-layer GCN, 2-layer GAT (Velickovic et al. 2018).
   Out of fold BY PRODUCT: every product is assigned to one of 5 folds and gets its prediction from the model trained
   without that fold's labels. Otherwise labelled products (the training answers) would get confident predictions and
   the feature would mark them, i.e. encode the dataset-construction rule instead of category.
3. Query categories: an MLP from the zero-shot E5 embedding of the joined reviews to the leaf, out of fold over the
   same 5 folds as the stage-2 out-of-fold queries; dev and held-out queries use the model trained on all 17,000.
4. Features per (query, candidate): probability of the same leaf (sum_c q_c p_c) and of the same parent category,
   each raw and z-normalised within the query. LambdaMART is retrained with the final settings on 30 + 4 features and
   compared with the 30 (held-out Recall@10 + exact McNemar; 5-fold CV over the 18,000 fit queries; the share of
   training-answer products in the held-out top ten, as src.structure_check).
"""
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import binomtest

from src.ltr import train
from src.ltr_feature_ablation import (DEV_Q, K, OUT, PARAMS, ROUNDS, ZS_CACHE, build_matrices, cv_recall, hits_at10,
                                      load_signals)
from src.utils import save_metrics, set_seed

CACHE = OUT / "gnn_category"
KNN, FOLDS, SEED = 10, 5, 42
HIDDEN, DROPOUT, LR, WD, MAX_EPOCHS, PATIENCE = 256, 0.5, 0.01, 5e-4, 300, 30
GAT_HEADS, GAT_DIM = 4, 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # GPU: run with the 175 W power cap set
VARIANTS = ("mlp", "gcn", "gat")
ORACLE = "--oracle-query" in sys.argv  # ceiling test: the true leaf of every query (held-out included) replaces the classifier
RUN = "gnn-category-oracle-query" if ORACLE else "gnn-category"
t0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------------- graph
def knn_edges(x: torch.Tensor, k: int) -> torch.Tensor:
    """Symmetrised k-nearest-neighbour edges (cosine), without self loops: 2 x E, both directions."""
    path = CACHE / f"knn{k}.pt"
    if path.exists():
        return torch.load(path)
    x = F.normalize(x.float(), dim=1)
    nbr = []
    for s in range(0, len(x), 2048):
        sim = x[s:s + 2048] @ x.T
        sim[torch.arange(sim.shape[0]), torch.arange(s, s + sim.shape[0])] = -2.0
        nbr.append(sim.topk(k, dim=1).indices)
    nbr = torch.cat(nbr)
    src = torch.arange(len(x)).repeat_interleave(k)
    dst = nbr.reshape(-1)
    e = torch.cat([torch.stack([src, dst]), torch.stack([dst, src])], dim=1)
    e = torch.unique(e, dim=1)
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save(e, path)
    return e


def gcn_adjacency(edges: torch.Tensor, n: int) -> torch.Tensor:
    """D^-1/2 (A + I) D^-1/2 as a sparse CSR matrix."""
    loops = torch.arange(n)
    e = torch.cat([edges, torch.stack([loops, loops])], dim=1)
    deg = torch.zeros(n).index_add_(0, e[0], torch.ones(e.shape[1]))
    w = deg[e[0]].rsqrt() * deg[e[1]].rsqrt()
    return torch.sparse_coo_tensor(torch.stack([e[1], e[0]]), w, (n, n)).coalesce().to_sparse_csr()


# ---------------------------------------------------------------------------------------------------------- models
class MLP(nn.Module):
    def __init__(self, d_in, n_cls):
        super().__init__()
        self.l1, self.l2 = nn.Linear(d_in, HIDDEN), nn.Linear(HIDDEN, n_cls)

    def forward(self, x, graph=None):
        return self.l2(F.dropout(F.relu(self.l1(F.dropout(x, DROPOUT, self.training))), DROPOUT, self.training))


class GCN(nn.Module):
    """Two graph convolutions (Kipf & Welling): H' = A_hat H W."""
    def __init__(self, d_in, n_cls):
        super().__init__()
        self.l1, self.l2 = nn.Linear(d_in, HIDDEN), nn.Linear(HIDDEN, n_cls)

    def forward(self, x, adj):
        h = F.relu(adj @ self.l1(F.dropout(x, DROPOUT, self.training)))
        return adj @ self.l2(F.dropout(h, DROPOUT, self.training))


class GATLayer(nn.Module):
    """Graph attention (Velickovic et al.): softmax over each node's in-neighbours (incl. itself) of
    LeakyReLU(a_src . W h_j + a_dst . W h_i); returns the attention-weighted sum of W h_j, per head."""
    def __init__(self, d_in, heads, d_head):
        super().__init__()
        self.heads, self.d_head = heads, d_head
        self.w = nn.Linear(d_in, heads * d_head, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, d_head)); self.a_dst = nn.Parameter(torch.empty(heads, d_head))
        nn.init.xavier_uniform_(self.a_src); nn.init.xavier_uniform_(self.a_dst)

    def forward(self, x, edges):
        n = x.shape[0]
        h = self.w(x).view(n, self.heads, self.d_head)
        src, dst = edges
        e = F.leaky_relu((h * self.a_src).sum(-1)[src] + (h * self.a_dst).sum(-1)[dst], 0.2)      # E x H
        e_max = torch.full((n, self.heads), -1e9, device=x.device, dtype=e.dtype).scatter_reduce(0, dst[:, None].expand(-1, self.heads), e, "amax")
        a = torch.exp(e - e_max[dst])
        denom = torch.zeros(n, self.heads, device=x.device, dtype=a.dtype).index_add_(0, dst, a)
        a = F.dropout(a / denom[dst].clamp_min(1e-16), DROPOUT, self.training)
        out = torch.zeros(n, self.heads, self.d_head, device=x.device, dtype=h.dtype).index_add_(0, dst, a[..., None] * h[src])
        return out


class GAT(nn.Module):
    """Two attention layers: 4 heads concatenated (ELU), then one head; a linear map to the classes after the second
    aggregation (equivalent to projecting first, as attention-weighted sums commute with linear maps)."""
    def __init__(self, d_in, n_cls):
        super().__init__()
        self.g1 = GATLayer(d_in, GAT_HEADS, GAT_DIM)
        self.g2 = GATLayer(GAT_HEADS * GAT_DIM, 1, 64)
        self.out = nn.Linear(64, n_cls)

    def forward(self, x, edges):
        h = F.elu(self.g1(F.dropout(x, DROPOUT, self.training), edges).reshape(x.shape[0], -1))
        h = self.g2(F.dropout(h, DROPOUT, self.training), edges).squeeze(1)
        return self.out(h)


def fit_predict(variant, x, graph, y, train_idx, stop_idx, n_cls) -> torch.Tensor:
    """Full-batch training with early stopping on stop_idx; returns softmax probabilities for all rows."""
    set_seed(SEED)
    model = {"mlp": MLP, "gcn": GCN, "gat": GAT}[variant](x.shape[1], n_cls).to(DEVICE)
    x, y, train_idx, stop_idx = x.to(DEVICE), y.to(DEVICE), train_idx.to(DEVICE), stop_idx.to(DEVICE)
    graph = graph.to(DEVICE) if graph is not None else None
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    best, best_state, wait = float("inf"), None, 0
    for epoch in range(MAX_EPOCHS):
        model.train(); opt.zero_grad()
        loss = F.cross_entropy(model(x, graph)[train_idx], y[train_idx])
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            v = F.cross_entropy(model(x, graph)[stop_idx], y[stop_idx]).item()
        if v < best - 1e-4:
            best, best_state, wait = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        return F.softmax(model(x, graph), dim=1).cpu()


def split_stop(idx: torch.Tensor, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    perm = idx[torch.randperm(len(idx), generator=gen)]
    n_stop = len(idx) // 10
    return perm[n_stop:], perm[:n_stop]


# ---------------------------------------------------------------------------------------------------------- main
def main() -> None:
    torch.set_num_threads(8)
    ctx = load_signals()
    log("signals loaded")
    train_all, val, item_pos = ctx["train_all"], ctx["val"], ctx["item_pos"]
    train_q = train_all[DEV_Q:]
    n_items = len(item_pos)

    leaves = sorted({q["category_path"] for q in train_all + val})
    leaf_id = {p: i for i, p in enumerate(leaves)}
    parents = sorted({p.rsplit(" > ", 1)[0] for p in leaves})
    parent_id = {p: i for i, p in enumerate(parents)}
    to_parent = torch.zeros(len(leaves), len(parents))
    for p, i in leaf_id.items():
        to_parent[i, parent_id[p.rsplit(" > ", 1)[0]]] = 1.0
    n_cls = len(leaves)

    # products: labels from the 18,000 training answers only (held-out answers stay unlabelled)
    y_item = torch.full((n_items,), -1, dtype=torch.long)
    for q in train_all:
        y_item[item_pos[q["item_id"]]] = leaf_id[q["category_path"]]
    labelled = y_item >= 0
    gen = torch.Generator().manual_seed(SEED)
    item_fold = torch.randint(0, FOLDS, (n_items,), generator=gen)

    x_item = torch.load(ZS_CACHE / "catalog.pt").float()
    edges = knn_edges(x_item, KNN)
    adj = gcn_adjacency(edges, n_items)
    loops = torch.arange(n_items)
    gat_edges = torch.cat([edges, torch.stack([loops, loops])], dim=1)
    log(f"graph: {n_items} products, {edges.shape[1]} directed edges, {int(labelled.sum())} labelled, "
        f"{n_cls} leaves, {len(parents)} parents")

    metrics = {"graph": {"nodes": n_items, "directed_edges": int(edges.shape[1]), "knn": KNN,
                         "labelled_products": int(labelled.sum()), "leaves": n_cls, "parents": len(parents)}}
    item_prob = {}
    for variant in VARIANTS:
        path = CACHE / f"items_{variant}.pt"
        if path.exists():
            item_prob[variant] = torch.load(path).float()
        else:
            prob = torch.zeros(n_items, n_cls)
            graph = {"mlp": None, "gcn": adj, "gat": gat_edges}[variant]
            for f in range(FOLDS):
                tr, stop = split_stop(torch.where(labelled & (item_fold != f))[0], gen)
                p = fit_predict(variant, x_item, graph, y_item, tr, stop, n_cls)
                prob[item_fold == f] = p[item_fold == f]
                log(f"{variant} fold {f} done")
            torch.save(prob.half(), path)
            item_prob[variant] = prob
        prob = item_prob[variant]
        pred = prob.argmax(1)
        conf = prob.max(1).values
        unl = ~labelled
        metrics[f"items_{variant}"] = {
            "oof_top1_acc_labelled": float((pred[labelled] == y_item[labelled]).float().mean()),
            "heldout_answers_top1_acc": float(np.mean([int(pred[item_pos[q["item_id"]]]) == leaf_id[q["category_path"]]
                                                       for q in val])),
            "mean_confidence_labelled": float(conf[labelled].mean()),
            "mean_confidence_unlabelled": float(conf[unl].mean())}
        log(f"{variant}: " + ", ".join(f"{k} {v:.3f}" for k, v in metrics[f'items_{variant}'].items()))

    # queries: out of fold over the stage-2 folds; dev and held-out from the model trained on all 17,000
    qpath = CACHE / "queries.pt"
    if qpath.exists():
        q_prob = torch.load(qpath)
    else:
        xq = torch.load(ZS_CACHE / "train_join.pt").float()
        yq = torch.tensor([leaf_id[q["category_path"]] for q in train_q])
        q_fold = torch.empty(len(train_q), dtype=torch.long)
        q_fold[ctx["rows"]] = ctx["oof_fold"]
        oof = torch.zeros(len(train_q), n_cls)
        for f in range(FOLDS):
            tr, stop = split_stop(torch.where(q_fold != f)[0], gen)
            p = fit_predict("mlp", xq, None, yq, tr, stop, n_cls)
            oof[q_fold == f] = p[q_fold == f]
        tr, stop = split_stop(torch.arange(len(train_q)), gen)
        x_all = torch.cat([xq, torch.load(ZS_CACHE / "dev_join.pt").float(), torch.load(ZS_CACHE / "val_join.pt").float()])
        p_all = fit_predict("mlp", x_all, None, torch.cat([yq, torch.zeros(3000, dtype=torch.long)]), tr, stop, n_cls)
        q_prob = {"oof": oof[ctx["rows"]], "dev": p_all[len(train_q):len(train_q) + DEV_Q],
                  "val": p_all[len(train_q) + DEV_Q:]}
        torch.save(q_prob, qpath)
    acc = lambda p, qs: float((p.argmax(1) == torch.tensor([leaf_id[q["category_path"]] for q in qs])).float().mean())
    metrics["queries"] = {"oof_top1_acc": acc(q_prob["oof"], [train_q[n] for n in ctx["rows"].tolist()]),
                          "dev_top1_acc": acc(q_prob["dev"], train_all[:DEV_Q]), "val_top1_acc": acc(q_prob["val"], val)}
    log("queries: " + ", ".join(f"{k} {v:.3f}" for k, v in metrics["queries"].items()))
    if ORACLE:
        one_hot = lambda qs: F.one_hot(torch.tensor([leaf_id[q["category_path"]] for q in qs]), n_cls).float()
        q_prob = {"oof": one_hot([train_q[n] for n in ctx["rows"].tolist()]), "dev": one_hot(train_all[:DEV_Q]),
                  "val": one_hot(val)}
        log("oracle: true query leaves")

    # features: same leaf / same parent probability per (query, candidate)
    for split, (qs, cands, *_rest) in ctx["signals"].items():
        idx = torch.tensor([[item_pos[i] for i in c[:K]] for c in cands])
        qp = q_prob[split].float()
        for variant in VARIANTS:
            ip = item_prob[variant]
            leaf, par = torch.zeros(len(qs), K), torch.zeros(len(qs), K)
            for s in range(0, len(qs), 1000):
                cand_p = ip[idx[s:s + 1000]]                                       # n x K x C
                leaf[s:s + 1000] = torch.einsum("nc,nkc->nk", qp[s:s + 1000], cand_p)
                par[s:s + 1000] = torch.einsum("nc,nkc->nk", qp[s:s + 1000] @ to_parent, cand_p @ to_parent)
            ctx["extra"][split][f"cat_{variant}_leaf"] = leaf
            ctx["extra"][split][f"cat_{variant}_parent"] = par
    names, X, y = build_matrices(ctx, check_names=False)
    log("feature matrices built")

    base = [i for i, n in enumerate(names) if not n.startswith("cat_")]
    X_fit = np.vstack([X["dev"], X["oof"]]); y_fit = np.concatenate([y["dev"], y["oof"]])
    yv = y["val"].reshape(-1, K)
    val_cands = ctx["signals"]["val"][1]
    linked = {q["item_id"] for q in train_all}
    gold = [q["item_id"] for q in val]

    def structure(model, keep):
        s = model.predict(X["val"][:, keep]).reshape(-1, K)
        order = np.argsort(-s, axis=1, kind="stable")
        top = [[val_cands[n][j] for j in order[n]] for n in range(len(gold))]
        return {"linked_share_top10": sum(i in linked for t in top for i in t[:10]) / (10 * len(gold)),
                "recall@10_without_linked": float(np.mean([g in [i for i in t if i not in linked][:10]
                                                           for g, t in zip(gold, top)]))}

    def diagnose(model, keep):
        """On the baseline ranking (held-out): (a) of the products ranked above the correct one (correct product in
        ranks 2-30), the share whose predicted leaf (GAT) equals the correct product's predicted leaf; (b) per
        variant, how often the correct product has a higher same-leaf feature than the mean of those above it."""
        s = model.predict(X["val"][:, keep]).reshape(-1, K)
        order = np.argsort(-s, axis=1, kind="stable")
        gat_leaf = item_prob["gat"].argmax(1)
        same, above_n, better = 0, 0, {v: 0 for v in VARIANTS}
        n_q = 0
        for n, g in enumerate(gold):
            cands = val_cands[n]
            ranked = [cands[j] for j in order[n]]
            if g not in ranked[1:30]:
                continue
            r = ranked.index(g); n_q += 1
            above = [item_pos[i] for i in ranked[:r]]
            same += int((gat_leaf[above] == gat_leaf[item_pos[g]]).sum()); above_n += len(above)
            jg, ja = cands.index(g), [cands.index(i) for i in ranked[:r]]
            for v in VARIANTS:
                f = ctx["extra"]["val"][f"cat_{v}_leaf"][n]
                better[v] += int(f[jg] > f[ja].mean())
        return {"queries_correct_in_ranks_2_30": n_q / len(gold),
                "above_correct_same_predicted_leaf_gat": same / max(above_n, 1),
                **{f"correct_beats_above_on_leaf_{v}": better[v] / max(n_q, 1) for v in VARIANTS}}

    res, base_hits = {}, None
    for label, extra_cols in [("30 features (final)", [])] + [(f"+ {v.upper()} category", [f"cat_{v}_leaf", f"cat_{v}_leaf_z",
                              f"cat_{v}_parent", f"cat_{v}_parent_z"]) for v in VARIANTS]:
        keep = base + [names.index(c) for c in extra_cols]
        kn = [names[i] for i in keep]
        m = train(X_fit[:, keep], y_fit, K, PARAMS, ROUNDS, kn)
        h = hits_at10(m, X["val"], yv, keep)
        if base_hits is None:
            base_hits = h
            metrics["diagnostics"] = diagnose(m, keep)
            log("diagnostics: " + ", ".join(f"{k} {v:.3f}" for k, v in metrics["diagnostics"].items()))
        g, l = int(((h == 1) & (base_hits == 0)).sum()), int(((h == 0) & (base_hits == 1)).sum())
        gain = m.feature_importance("gain")
        res[label] = {"val_recall@10": float(h.mean()), "gained_vs_base": g, "lost_vs_base": l,
                      "mcnemar_p": float(binomtest(g, g + l, 0.5).pvalue) if g + l else 1.0,
                      "cv18k_recall@10": cv_recall(X_fit, y_fit, keep, kn),
                      "category_gain_share": float(gain[len(base):].sum() / gain.sum()),
                      **structure(m, keep)}
        r = res[label]
        log(f"{label:24s} held-out {r['val_recall@10']:.4f} (+{g}/-{l}, p={r['mcnemar_p']:.3f}) | CV "
            f"{r['cv18k_recall@10']:.4f} | category gain share {r['category_gain_share']:.3f} | linked share "
            f"{r['linked_share_top10']:.3f}, R@10 without linked {r['recall@10_without_linked']:.4f}")
    metrics["ranker"] = res
    save_metrics(RUN, metrics, {
        "graph": f"{KNN}-NN over zero-shot E5 product embeddings, symmetrised", "node_features": "zero-shot E5 (768)",
        "labels": "leaf category of the 18,000 training-answer products; held-out answers unlabelled",
        "product_folds": f"{FOLDS} random folds by product (seed {SEED}); each product predicted by the model without its fold's labels",
        "models": {"hidden": HIDDEN, "dropout": DROPOUT, "lr": LR, "weight_decay": WD, "max_epochs": MAX_EPOCHS,
                   "patience": PATIENCE, "gat_heads": GAT_HEADS, "gat_head_dim": GAT_DIM, "layers": 2},
        "query_model": ("ORACLE: true leaf of every query" if ORACLE else
                        "MLP on zero-shot E5 joined-review embedding, out of fold over the stage-2 folds"),
        "ranker": {"lgb_params": PARAMS, "rounds": ROUNDS, "trained_on": "1000 dev + 17000 out-of-fold queries"}})


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)[-1]
        print(f"error {type(e).__name__} at {Path(tb.filename).name}:{tb.lineno}")
        sys.exit(1)
