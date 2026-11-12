"""Late interaction (ColBERT-style MaxSim) on top of the fine-tuned e5: a re-ranking signal for its candidates.

Every token of the reviews and of the product keeps its own vector (the fine-tuned e5's token states, projected to
128 dimensions and normalised), and a pair's score is MaxSim: for each query token, its best match among the
product's tokens, summed over the query tokens. The e5 squeezes each side into one vector; here a detail named in
one review (a size, a material, a model number) can match the product's words directly. Unlike the cross-encoders,
both sides are read at full length (512 / 384 tokens), and each product is encoded once, not once per pair.

Training: contrastive, like the e5 (in-batch negatives plus one hard negative from the retriever's ranks 3-29),
with the cached (GradCache) loss so a batch of 64 fits in memory. The projection is new and starts random.
"""

import time
from pathlib import Path

import torch
from torch import nn
from sentence_transformers import MultiVectorEncoder, MultiVectorEncoderTrainer, MultiVectorEncoderTrainingArguments
from sentence_transformers.base.modules import Normalize, Transformer
from sentence_transformers.base.modules.dense import Dense
from sentence_transformers.base.sampler import BatchSamplers
from sentence_transformers.multi_vector_encoder.evaluation import MultiVectorRerankingEvaluator
from sentence_transformers.multi_vector_encoder.losses import CachedMultiVectorMultipleNegativesRankingLoss
from sentence_transformers.multi_vector_encoder.modules import MultiVectorMask

from src.data import query_text
from src.dense import triplet_dataset
from src.rerank import autocast_ctx

PROMPTS = {"query": "query: ", "document": "passage: "}   # e5's prefixes, as the backbone was trained with


def build(base: str, query_len: int, doc_len: int, dim: int, device: str) -> MultiVectorEncoder:
    """The backbone of `base` (a SentenceTransformer folder, e.g. the fine-tuned e5) with a fresh token projection."""
    backbone = Transformer(base, query_length=query_len, document_length=doc_len, max_seq_length=max(query_len, doc_len))
    projection = Dense(in_features=backbone.get_embedding_dimension(), out_features=dim, bias=False,
                       activation_function=nn.Identity(), module_input_name="token_embeddings")
    return MultiVectorEncoder(modules=[backbone, projection, MultiVectorMask(), Normalize(module_input_name="token_embeddings")],
                              device=device, prompts=PROMPTS)


def reranking_evaluator(queries: list[dict], cands: list[list[str]], doc_text: dict[str, str], k: int,
                        name: str) -> MultiVectorRerankingEvaluator:
    """Re-ranking of each query's top-k candidates (the correct product added if the retriever missed it)."""
    samples = [{"query": query_text(q), "positive": [doc_text[q["item_id"]]],
                "negative": [doc_text[i] for i in c[:k] if i != q["item_id"]]} for q, c in zip(queries, cands)]
    return MultiVectorRerankingEvaluator(samples, at_k=10, name=name, write_csv=False, batch_size=32)


def train(base: str, train_q: list[dict], dev_q: list[dict], train_cands: list[list[str]], dev_cands: list[list[str]],
          doc_text: dict[str, str], out_dir: Path, run_name: str, *, query_len: int = 512, doc_len: int = 384,
          dim: int = 128, passes: int = 1, lr: float = 3e-5, batch: int = 64, mini_batch: int = 16,
          score_mini_batch: int = 8, neg_range: tuple[int, int] = (3, 30), dev_eval_queries: int = 500,
          dev_docs: int = 30, smoke: bool = False, device: str = "cuda") -> dict:
    """Train with early stopping on the dev re-ranking nDCG@10; saves the best model to out_dir/final (not in a smoke
    run: one step, nothing saved). Returns the dev metric before and after, and the minutes."""
    model = build(base, query_len, doc_len, dim, device)
    train_ds = triplet_dataset(train_q, train_cands, doc_text, neg_range, seed=42, passes=passes)
    dev_ds = triplet_dataset(dev_q, dev_cands, doc_text, neg_range, seed=43)
    evaluator = reranking_evaluator(dev_q[:dev_eval_queries], dev_cands[:dev_eval_queries], doc_text, dev_docs, "dev-li")
    with autocast_ctx():
        before = evaluator(model)[evaluator.primary_metric]   # also sets the name_ prefix on primary_metric
    every = 0.2 if passes == 1 else 0.1
    args = MultiVectorEncoderTrainingArguments(
        output_dir=str(out_dir), num_train_epochs=1, max_steps=1 if smoke else -1,
        per_device_train_batch_size=batch, per_device_eval_batch_size=batch, learning_rate=lr, weight_decay=0.01,
        warmup_steps=0.1, lr_scheduler_type="linear", bf16=torch.cuda.is_available(),
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        prompts={"anchor": PROMPTS["query"], "positive": PROMPTS["document"], "negative": PROMPTS["document"]},
        eval_strategy="steps", eval_steps=every, save_strategy="steps", save_steps=every, save_total_limit=2,
        logging_steps=0.02, logging_first_step=True, load_best_model_at_end=True,
        metric_for_best_model=f"eval_{evaluator.primary_metric}", greater_is_better=True, report_to="none",
        run_name=run_name, seed=42)
    # MaxSim is an unnormalised sum over query tokens: the loss's default scale 1.0 is the right one (not e5's 20)
    loss = CachedMultiVectorMultipleNegativesRankingLoss(model, mini_batch_size=mini_batch,
                                                         score_mini_batch_size=score_mini_batch)
    trainer = MultiVectorEncoderTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=dev_ds,
                                        loss=loss, evaluator=evaluator)
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    with autocast_ctx():
        after = evaluator(model)[evaluator.primary_metric]
    if not smoke:
        model.save_pretrained(str(out_dir / "final"))
    del model, trainer
    torch.cuda.empty_cache()
    return {"metric": evaluator.primary_metric, "before": before, "after": after, "minutes": minutes,
            "train_rows": len(train_ds)}


def stamp(model_dir: Path) -> str:
    """Identifies one trained model (its folder name and weight files' times): cached scores must match it."""
    times = sorted(p.stat().st_mtime_ns for p in model_dir.rglob("*.safetensors"))
    return f"{model_dir.parent.name}:{times[-1] if times else 0}"


def candidate_scores(model: MultiVectorEncoder, queries: list[dict], cands: list[list[str]], doc_text: dict[str, str],
                     k: int, batch_size: int = 32, doc_chunk: int = 4096) -> torch.Tensor:
    """MaxSim score of each query's first k candidates: (num_queries, k). Each distinct product is encoded once
    (its token vectors kept in fp16 on the CPU), then every query is scored against its own candidates."""
    model.eval()
    needed = sorted({i for c in cands for i in c[:k]})
    docs = {}
    with torch.inference_mode(), autocast_ctx():
        for s in range(0, len(needed), doc_chunk):
            ids = needed[s:s + doc_chunk]
            embs = model.encode_document([doc_text[i] for i in ids], batch_size=batch_size, show_progress_bar=False)
            docs.update({i: e.half().cpu() for i, e in zip(ids, embs)})
        out = torch.empty(len(queries), k)
        dev = model.device
        for s in range(0, len(queries), 256):
            q_embs = model.encode_query([query_text(q) for q in queries[s:s + 256]], batch_size=batch_size,
                                        show_progress_bar=False)
            for j, q in enumerate(q_embs):
                c = cands[s + j][:k]
                out[s + j] = model.similarity([q.to(dev).float()], [docs[i].to(dev).float() for i in c])[0].float().cpu()
    return out


def cached_scores(path: Path, load_model, model_stamp: str, queries: list[dict], cands: list[list[str]],
                  doc_text: dict[str, str], k: int) -> torch.Tensor:
    """Scores from `path` if made by `model_stamp` for exactly these candidates; otherwise computed with
    `load_model()` and saved. Same file layout as the cross-encoders' caches (src.rerank.cached_ce_scores)."""
    items = [c[:k] for c in cands]
    if path.exists():
        cache = torch.load(path)
        if cache["items"] == items and cache.get("ce") == model_stamp:
            return cache["scores"]
        print(f"{path.name}: candidates or model changed, re-scoring")
    s = candidate_scores(load_model(), queries, cands, doc_text, k)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"items": items, "scores": s, "ce": model_stamp, "per_review": False}, path)
    return s


def load(model_dir: Path, device: str) -> MultiVectorEncoder:
    return MultiVectorEncoder(str(model_dir), device=device)
