"""Learning-to-rank re-ranking: a cross-encoder scores (reviews, product) pairs for a retriever's top-k candidates.

Training data comes from the retriever's own mistakes: for each training query, the correct product is the positive
and the highest-ranked wrong products are hard negatives. Each query has exactly one correct product, so mined
negatives are never false negatives.
"""

import random
from contextlib import nullcontext

import torch
from datasets import Dataset
from sentence_transformers import CrossEncoder
from sentence_transformers.cross_encoder.evaluation import CrossEncoderRerankingEvaluator

from src.data import query_text


def autocast_ctx():
    """bf16/fp16 autocast for model calls outside the trainer (which has its own autocast)."""
    if not torch.cuda.is_available():
        return nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast("cuda", dtype=dtype)


def hard_negatives(candidates: list[str], gold: str, pool: int, num_neg: int, rng: random.Random) -> list[str]:
    """`num_neg` wrong products drawn from the retriever's top-`pool`, hardest first when pool == num_neg."""
    wrong = [c for c in candidates[:pool] if c != gold]
    return wrong[:num_neg] if pool <= num_neg else rng.sample(wrong, min(num_neg, len(wrong)))


def pointwise_dataset(queries: list[dict], cands: list[list[str]], doc_text: dict[str, str], pool: int,
                      num_neg: int, seed: int) -> Dataset:
    """(query, product, label) rows for BinaryCrossEntropyLoss: one positive and `num_neg` negatives per query."""
    rng = random.Random(seed)
    rows = {"query": [], "text": [], "label": []}
    for q, c in zip(queries, cands):
        qt = query_text(q)
        for iid, label in [(q["item_id"], 1.0)] + [(n, 0.0) for n in hard_negatives(c, q["item_id"], pool, num_neg, rng)]:
            rows["query"].append(qt)
            rows["text"].append(doc_text[iid])
            rows["label"].append(label)
    return Dataset.from_dict(rows)


def listwise_dataset(queries: list[dict], cands: list[list[str]], doc_text: dict[str, str], pool: int,
                     num_neg: int, seed: int) -> Dataset:
    """(query, [products], [labels]) rows for listwise losses such as LambdaLoss; the positive's slot is shuffled."""
    rng = random.Random(seed)
    rows = {"query": [], "docs": [], "labels": []}
    for q, c in zip(queries, cands):
        items = [(q["item_id"], 1.0)] + [(n, 0.0) for n in hard_negatives(c, q["item_id"], pool, num_neg, rng)]
        rng.shuffle(items)
        rows["query"].append(query_text(q))
        rows["docs"].append([doc_text[i] for i, _ in items])
        rows["labels"].append([lab for _, lab in items])
    return Dataset.from_dict(rows)


def reranking_evaluator(queries: list[dict], cands: list[list[str]], doc_text: dict[str, str], k: int,
                        name: str, batch_size: int) -> CrossEncoderRerankingEvaluator:
    """Re-rank each query's retrieved top-k; a positive the retriever missed counts as not found."""
    samples = [{"query": query_text(q), "positive": [doc_text[q["item_id"]]], "documents": [doc_text[i] for i in c[:k]]}
               for q, c in zip(queries, cands)]
    return CrossEncoderRerankingEvaluator(samples=samples, batch_size=batch_size, name=name,
                                          always_rerank_positives=False, show_progress_bar=False, write_csv=False)


def rerank(model: CrossEncoder, queries: list[dict], cands: list[list[str]], doc_text: dict[str, str], k: int,
           batch_size: int) -> list[list[str]]:
    """Re-order each query's top-k candidates by cross-encoder score; returns the k item_ids per query, best first."""
    pairs, spans = [], []
    for q, c in zip(queries, cands):
        qt = query_text(q)
        spans.append(len(c[:k]))
        pairs += [(qt, doc_text[i]) for i in c[:k]]
    with autocast_ctx(), torch.inference_mode():
        scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=True, convert_to_tensor=True).float().cpu()
    ranked, start = [], 0
    for c, n in zip(cands, spans):
        order = scores[start:start + n].argsort(descending=True).tolist()
        ranked.append([c[j] for j in order])
        start += n
    return ranked
