"""Dense retrieval: encode products and queries with a sentence-embedding model, search by cosine similarity on the GPU.

Embeddings are cached under outputs/embeddings/<model>/ so each text is encoded once.
"""

import random
from pathlib import Path

import torch
from datasets import Dataset
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.evaluation import InformationRetrievalEvaluator

from src.data import product_text, query_text

EMB_DIR = Path(__file__).resolve().parent.parent / "outputs" / "embeddings"


def load_model(name: str, max_seq_length: int, device: str) -> SentenceTransformer:
    model = SentenceTransformer(name, device=device)
    model.max_seq_length = max_seq_length
    if device == "cuda":
        model.half()  # fp16 inference: about 2x faster, same ranking quality
    return model


def encode(model: SentenceTransformer, texts: list[str], prefix: str, batch_size: int) -> torch.Tensor:
    """L2-normalised fp16 embeddings on the CPU, one row per text."""
    emb = model.encode([prefix + t for t in texts], batch_size=batch_size, convert_to_tensor=True,
                       normalize_embeddings=True, show_progress_bar=True)
    return emb.half().cpu()


def cached(path: Path, compute) -> torch.Tensor:
    if path.exists():
        return torch.load(path)
    emb = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(emb, path)
    return emb


def catalog_embeddings(model, catalog: list[dict], cache_dir: Path, prefix: str, batch_size: int) -> torch.Tensor:
    return cached(cache_dir / "catalog.pt",
                  lambda: encode(model, [product_text(it) for it in catalog], prefix, batch_size))


def query_embeddings(model, queries: list[dict], mode: str, cache_path: Path, prefix: str,
                     batch_size: int) -> torch.Tensor:
    """mode 'join': the five reviews joined into one text. mode 'mean': each review encoded alone, then averaged."""
    def compute():
        if mode == "join":
            return encode(model, [query_text(q) for q in queries], prefix, batch_size)
        texts, owner = [], []
        for i, q in enumerate(queries):
            for r in q["reviews"]:
                texts.append(r.get("text") or "")
                owner.append(i)
        per_review = encode(model, texts, prefix, batch_size).float()
        sums = torch.zeros(len(queries), per_review.shape[1]).index_add_(0, torch.tensor(owner), per_review)
        return torch.nn.functional.normalize(sums, dim=1).half()
    return cached(cache_path, compute)


def dense_search(q_emb: torch.Tensor, d_emb: torch.Tensor, item_ids: list[str], k: int, device: str,
                 batch_size: int = 2048, return_scores: bool = False):
    """Top-k item_ids per query by cosine similarity (embeddings are already normalised).

    With `return_scores`, also returns a (num_queries, k) float tensor of the matching cosine similarities.
    """
    dtype = torch.float16 if device == "cuda" else torch.float32
    docs = d_emb.to(device, dtype)
    ranked, scores = [], []
    for start in range(0, len(q_emb), batch_size):
        q = q_emb[start:start + batch_size].to(device, dtype)
        top = (q @ docs.T).float().topk(k, dim=1)
        ranked += [[item_ids[j] for j in row] for row in top.indices.cpu().tolist()]
        scores.append(top.values.cpu())
    return (ranked, torch.cat(scores)) if return_scores else ranked


def triplet_dataset(queries: list[dict], cands: list[list[str]], doc_text: dict[str, str], neg_range: tuple[int, int],
                    seed: int, passes: int = 1) -> Dataset:
    """(anchor, positive, negative) rows for MultipleNegativesRankingLoss.

    anchor = the five reviews joined, positive = the correct product, negative = one wrong product drawn from the
    retriever's ranks neg_range[0]..neg_range[1]-1 (a hard negative; never the correct product, since each query
    has exactly one). With `passes` > 1 every query appears `passes` times, each time with a different hard negative
    (like that many epochs with fresh negatives; the no-duplicates batch sampler keeps a query's copies in different
    batches). Prefixes ("query: " / "passage: ") are added by the trainer's `prompts`, not here.
    """
    rng = random.Random(seed)
    rows = {"anchor": [], "positive": [], "negative": []}
    for q, c in zip(queries, cands):
        wrong = [i for i in c[neg_range[0]:neg_range[1]] if i != q["item_id"]]
        negatives = [rng.choice(wrong)] if passes == 1 else rng.sample(wrong, min(passes, len(wrong)))
        for neg in negatives:
            rows["anchor"].append(query_text(q))
            rows["positive"].append(doc_text[q["item_id"]])
            rows["negative"].append(doc_text[neg])
    return Dataset.from_dict(rows)


def retrieval_evaluator(queries: list[dict], cands: list[list[str]], doc_text: dict[str, str], corpus_size: int,
                        name: str, query_prefix: str, passage_prefix: str, seed: int) -> InformationRetrievalEvaluator:
    """Recall/nDCG on held-out queries against a catalog slice: every gold product, the queries' retrieved
    candidates (the hard part), and random other products up to `corpus_size`. Encoding the full 50,000-product
    catalog at every evaluation would dominate training time."""
    keep = {q["item_id"] for q in queries} | {i for c in cands for i in c}
    rest = sorted(set(doc_text) - keep)
    keep |= set(random.Random(seed).sample(rest, max(0, min(len(rest), corpus_size - len(keep)))))
    return InformationRetrievalEvaluator(
        queries={q["query_id"]: query_text(q) for q in queries},
        corpus={i: doc_text[i] for i in sorted(keep)},
        relevant_docs={q["query_id"]: {q["item_id"]} for q in queries},
        accuracy_at_k=[1, 10], precision_recall_at_k=[10, 100], ndcg_at_k=[10], mrr_at_k=[10], map_at_k=[100],
        name=name, batch_size=64, write_csv=False, query_prompt=query_prefix, corpus_prompt=passage_prefix)


def finetune(base: str, train: list[dict], dev: list[dict], train_cands: list[list[str]], dev_cands: list[list[str]],
             doc_text: dict[str, str], out_dir: Path, run_name: str, *, max_len: int = 512, epochs: int = 1,
             lr: float = 2e-5, batch: int = 128, mini_batch: int = 16, neg_range: tuple[int, int] = (3, 30),
             eval_corpus: int = 20000, query_prefix: str = "query: ", passage_prefix: str = "passage: ",
             passes: int = 1, smoke: bool = False, device: str = "cuda") -> dict:
    """Contrastive fine-tuning (CachedMultipleNegativesRankingLoss: in-batch negatives + one hard negative from
    each query's `train_cands` ranks neg_range), early stopping on `dev`. `passes` > 1: each training query is
    seen that many times, each time with a different hard negative (evaluated every 0.1 of training instead of
    0.2). Saves the best model to out_dir/final (not in a smoke run: one step, nothing saved). Returns the dev
    metric before and after, and the minutes."""
    import time
    from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments
    from sentence_transformers.base.sampler import BatchSamplers
    from sentence_transformers.sentence_transformer.losses import CachedMultipleNegativesRankingLoss
    from src.rerank import autocast_ctx

    train_ds = triplet_dataset(train, train_cands, doc_text, neg_range, seed=42, passes=passes)
    every = 0.2 if passes == 1 else 0.1
    dev_ds = triplet_dataset(dev, dev_cands, doc_text, neg_range, seed=43)
    evaluator = retrieval_evaluator(dev, dev_cands, doc_text, eval_corpus, "dev-ir", query_prefix, passage_prefix,
                                    seed=42)
    st = SentenceTransformer(base, device=device)  # fp32 weights; bf16 autocast during training
    st.max_seq_length = max_len
    with autocast_ctx():
        before = evaluator(st)[evaluator.primary_metric]  # sets the name_ prefix on primary_metric
    args = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir), num_train_epochs=epochs, max_steps=1 if smoke else -1,
        per_device_train_batch_size=batch, per_device_eval_batch_size=batch, learning_rate=lr,
        weight_decay=0.01, warmup_steps=0.1, lr_scheduler_type="linear", bf16=torch.cuda.is_available(),
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        prompts={"anchor": query_prefix, "positive": passage_prefix, "negative": passage_prefix},
        eval_strategy="steps", eval_steps=every, save_strategy="steps", save_steps=every, save_total_limit=2,
        logging_steps=0.02, logging_first_step=True, load_best_model_at_end=True,
        metric_for_best_model=f"eval_{evaluator.primary_metric}", greater_is_better=True, report_to="none",
        run_name=run_name, seed=42)
    trainer = SentenceTransformerTrainer(model=st, args=args, train_dataset=train_ds, eval_dataset=dev_ds,
                                         loss=CachedMultipleNegativesRankingLoss(st, mini_batch_size=mini_batch),
                                         evaluator=evaluator)
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    with autocast_ctx():
        after = evaluator(st)[evaluator.primary_metric]
    if not smoke:
        st.save_pretrained(str(out_dir / "final"))
    del st, trainer
    torch.cuda.empty_cache()
    return {"metric": evaluator.primary_metric, "before": before, "after": after, "minutes": minutes}


def review_embeddings(model, queries: list[dict], cache_path: Path, prefix: str, batch_size: int) -> torch.Tensor:
    """Each review encoded on its own: a (num_queries, 5, dim) fp16 tensor (every instance has exactly 5 reviews)."""
    def compute():
        texts = [r.get("text") or "" for q in queries for r in q["reviews"]]
        assert len(texts) == 5 * len(queries), "expected exactly five reviews per query"
        return encode(model, texts, prefix, batch_size).view(len(queries), 5, -1)
    return cached(cache_path, compute)


def candidate_similarity(q_emb: torch.Tensor, d_emb: torch.Tensor, cands: list[list[str]], item_pos: dict[str, int],
                         k: int, device: str, batch_size: int = 500) -> torch.Tensor:
    """Cosine similarity between each query vector and its first k candidates: (num_queries, k).
    With per-review query vectors (num_queries, 5, dim), returns (num_queries, 5, k)."""
    idx = torch.tensor([[item_pos[i] for i in c[:k]] for c in cands])
    out = []
    for s in range(0, len(cands), batch_size):
        docs = d_emb[idx[s:s + batch_size]].to(device).float()                     # b x k x d
        q = q_emb[s:s + batch_size].to(device).float()
        sims = torch.einsum("bd,bkd->bk", q, docs) if q.dim() == 2 else torch.einsum("brd,bkd->brk", q, docs)
        out.append(sims.cpu())
    return torch.cat(out)
