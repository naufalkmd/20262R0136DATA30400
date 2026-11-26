"""Learning-to-rank re-ranking: a cross-encoder scores (reviews, product) pairs for a retriever's top-k candidates.

Training data comes from the retriever's own mistakes: for each training query, the correct product is the positive
and the highest-ranked wrong products are hard negatives. Each query has exactly one correct product, so mined
negatives are never false negatives.
"""

import random
from contextlib import nullcontext

import numpy as np
import torch
from datasets import Dataset
from sentence_transformers import CrossEncoder
from sentence_transformers.cross_encoder.evaluation import CrossEncoderRerankingEvaluator
from sentence_transformers.util import batch_to_device
from tqdm.auto import tqdm

from src.data import query_text


def ce_query_text(q: dict, max_words: int | None = None) -> str:
    """The joined reviews as the cross-encoder sees them, optionally cut to the first `max_words` words so long
    reviews leave room for the product text inside the 512-token limit (same cut in training and inference)."""
    text = query_text(q)
    return text if max_words is None else " ".join(text.split()[:max_words])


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
                      num_neg: int, seed: int, max_words: int | None = None) -> Dataset:
    """(query, product, label) rows for BinaryCrossEntropyLoss: one positive and `num_neg` negatives per query."""
    rng = random.Random(seed)
    rows = {"query": [], "text": [], "label": []}
    for q, c in zip(queries, cands):
        qt = ce_query_text(q, max_words)
        for iid, label in [(q["item_id"], 1.0)] + [(n, 0.0) for n in hard_negatives(c, q["item_id"], pool, num_neg, rng)]:
            rows["query"].append(qt)
            rows["text"].append(doc_text[iid])
            rows["label"].append(label)
    return Dataset.from_dict(rows)


def listwise_dataset(queries: list[dict], cands: list[list[str]], doc_text: dict[str, str], pool: int,
                     num_neg: int, seed: int, max_words: int | None = None) -> Dataset:
    """(query, [products], [labels]) rows for listwise losses such as LambdaLoss; the positive's slot is shuffled."""
    rng = random.Random(seed)
    rows = {"query": [], "docs": [], "labels": []}
    for q, c in zip(queries, cands):
        items = [(q["item_id"], 1.0)] + [(n, 0.0) for n in hard_negatives(c, q["item_id"], pool, num_neg, rng)]
        rng.shuffle(items)
        rows["query"].append(ce_query_text(q, max_words))
        rows["docs"].append([doc_text[i] for i, _ in items])
        rows["labels"].append([lab for _, lab in items])
    return Dataset.from_dict(rows)


def contrastive_dataset(queries: list[dict], cands: list[list[str]], doc_text: dict[str, str], pool: int,
                        num_neg: int, seed: int, max_words: int | None = None) -> Dataset:
    """(query, correct product, `num_neg` wrong products) rows for one softmax over each query's own candidates
    (localized contrastive estimation): columns anchor, positive, negative_1 ... negative_<num_neg>. The wrong
    products are drawn as in `pointwise_dataset` (same seed, same products)."""
    rng = random.Random(seed)
    rows = {"anchor": [], "positive": [], **{f"negative_{j + 1}": [] for j in range(num_neg)}}
    for q, c in zip(queries, cands):
        negatives = hard_negatives(c, q["item_id"], pool, num_neg, rng)
        if len(negatives) < num_neg:  # fewer wrong products than asked: cannot happen with a pool of 30 and 7 negatives
            continue
        rows["anchor"].append(ce_query_text(q, max_words))
        rows["positive"].append(doc_text[q["item_id"]])
        for j, iid in enumerate(negatives):
            rows[f"negative_{j + 1}"].append(doc_text[iid])
    return Dataset.from_dict(rows)


def reranking_evaluator(queries: list[dict], cands: list[list[str]], doc_text: dict[str, str], k: int,
                        name: str, batch_size: int, max_words: int | None = None) -> CrossEncoderRerankingEvaluator:
    """Re-rank each query's retrieved top-k; a positive the retriever missed counts as not found."""
    samples = [{"query": ce_query_text(q, max_words), "positive": [doc_text[q["item_id"]]], "documents": [doc_text[i] for i in c[:k]]}
               for q, c in zip(queries, cands)]
    return CrossEncoderRerankingEvaluator(samples=samples, batch_size=batch_size, name=name,
                                          always_rerank_positives=False, show_progress_bar=False, write_csv=False)


def train_cross_encoder(base: str, train: list[dict], dev: list[dict], train_cands: list[list[str]],
                        dev_cands: list[list[str]], doc_text: dict[str, str], out_dir, run_name: str, *,
                        loss: str = "pointwise", max_len: int = 512, neg_pool: int = 30, num_neg: int = 7,
                        dev_docs: int = 50, epochs: int = 1, lr: float = 2e-5, batch: int = 32,
                        max_words: int | None = None, smoke: bool = False) -> tuple[CrossEncoder, dict]:
    """Fine-tune a cross-encoder on hard negatives from the retriever's candidates (`loss` 'pointwise': binary
    cross-entropy with pos_weight num_neg; 'listwise': LambdaLoss), with early stopping on re-ranking the dev
    queries' top-`dev_docs`. Saves the best model to out_dir/final (not in a smoke run: one step, nothing saved).
    Returns the trained model and its dev nDCG@10 before and after, and the minutes."""
    import time
    from transformers import EarlyStoppingCallback
    from sentence_transformers import CrossEncoderTrainer, CrossEncoderTrainingArguments
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss, LambdaLoss

    build = pointwise_dataset if loss == "pointwise" else listwise_dataset
    train_ds = build(train, train_cands, doc_text, neg_pool, num_neg, seed=42, max_words=max_words)
    dev_ds = build(dev, dev_cands, doc_text, neg_pool, num_neg, seed=43, max_words=max_words)
    if loss == "pointwise":
        model = CrossEncoder(base, num_labels=1, max_length=max_len)
        loss_fn = BinaryCrossEntropyLoss(model, pos_weight=torch.tensor(float(num_neg)))
    else:  # listwise losses need raw scores: Identity activation
        model = CrossEncoder(base, num_labels=1, max_length=max_len, activation_fn=torch.nn.Identity())
        loss_fn = LambdaLoss(model, mini_batch_size=8)
    evaluator = reranking_evaluator(dev, dev_cands, doc_text, k=dev_docs, name="dev-rerank", batch_size=64,
                                    max_words=max_words)
    with autocast_ctx():
        before = evaluator(model)[evaluator.primary_metric]  # sets the name_ prefix on primary_metric
    args = CrossEncoderTrainingArguments(
        output_dir=str(out_dir), num_train_epochs=epochs, max_steps=1 if smoke else -1,
        per_device_train_batch_size=batch if loss == "pointwise" else 4,
        per_device_eval_batch_size=batch, learning_rate=lr, weight_decay=0.01,
        warmup_steps=0.1, lr_scheduler_type="linear", bf16=torch.cuda.is_available(),
        eval_strategy="steps", eval_steps=0.1, save_strategy="steps", save_steps=0.1, save_total_limit=2,
        logging_steps=0.01, logging_first_step=True, load_best_model_at_end=True,
        metric_for_best_model=f"eval_{evaluator.primary_metric}", greater_is_better=True, report_to="none",
        run_name=run_name, seed=42)
    trainer = CrossEncoderTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=dev_ds,
                                  loss=loss_fn, evaluator=evaluator,
                                  callbacks=[EarlyStoppingCallback(early_stopping_patience=3)])
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    with autocast_ctx():
        after = evaluator(model)[evaluator.primary_metric]
    if not smoke:
        model.save_pretrained(str(out_dir / "final"))
    return model, {"before": before, "after": after, "minutes": minutes,
                   "train_rows": len(train_ds), "dev_rows": len(dev_ds)}


def ce_scores(model: CrossEncoder, queries: list[dict], cands: list[list[str]], doc_text: dict[str, str], k: int,
              batch_size: int, max_words: int | None = None) -> torch.Tensor:
    """Cross-encoder score for each query's first k candidates: a (num_queries, k) float tensor.

    Same inputs and scores as `model.predict`, much faster: `predict` tokenises every (query, product) pair, so
    each query's text is tokenised k times, and the tokenizer's pair truncation is very slow on long texts.
    Here each query and each product is tokenised once, and pairs are assembled with the same truncation rule
    (`pair_lengths`; checked token-for-token against the tokenizer). Pairs are scored sorted by length so each
    batch needs little padding (bf16 autocast, as in training).
    """
    tok = model.tokenizer
    budget = model.max_length - tok.num_special_tokens_to_add(pair=True)
    # full token lists: the truncation rule depends on each side's true length, not a pre-cut one
    q_ids = tok([ce_query_text(q, max_words) for q in queries], add_special_tokens=False, verbose=False)["input_ids"]
    item_pos, p_ids = _tokenize_products(tok, cands, doc_text, k)
    pairs = []  # (query index, product index, kept query tokens, kept product tokens)
    for qi, c in enumerate(cands):
        assert len(c) >= k, "every query needs at least k candidates"
        for i in c[:k]:
            pi = item_pos[i]
            pairs.append((qi, pi) + pair_lengths(len(q_ids[qi]), len(p_ids[pi]), budget))
    return _score_pairs(model, q_ids, p_ids, pairs, batch_size).view(len(queries), k)


def review_ce_scores(model: CrossEncoder, queries: list[dict], cands: list[list[str]], doc_text: dict[str, str],
                     k: int, batch_size: int, chunk: int = 2000) -> torch.Tensor:
    """Cross-encoder score of each review on its own against each of the query's first k candidates: a
    (num_queries, 5, k) float tensor.

    The joined reviews are cut to fit the 512-token limit (for a typical query only the first two or three reviews
    fit beside the product text), so scoring each review alone lets the cross-encoder read all five. Same pair
    assembly and truncation as `ce_scores`; each text is tokenised once and `chunk` queries are scored at a time
    to bound memory.
    """
    tok = model.tokenizer
    budget = model.max_length - tok.num_special_tokens_to_add(pair=True)
    texts = [r.get("text") or "" for q in queries for r in q["reviews"]]
    assert len(texts) == 5 * len(queries), "expected exactly five reviews per query"
    r_ids = tok(texts, add_special_tokens=False, verbose=False)["input_ids"]
    item_pos, p_ids = _tokenize_products(tok, cands, doc_text, k)
    out = torch.empty(len(queries), 5, k)
    for s in range(0, len(queries), chunk):
        e = min(s + chunk, len(queries))
        pairs = []  # (review index, product index, kept review tokens, kept product tokens)
        for qi in range(s, e):
            assert len(cands[qi]) >= k, "every query needs at least k candidates"
            for ri in range(5 * qi, 5 * qi + 5):
                for i in cands[qi][:k]:
                    pi = item_pos[i]
                    pairs.append((ri, pi) + pair_lengths(len(r_ids[ri]), len(p_ids[pi]), budget))
        out[s:e] = _score_pairs(model, r_ids, p_ids, pairs, batch_size,
                                desc=f"Scoring reviews of queries {s}-{e}").view(e - s, 5, k)
    return out


def _tokenize_products(tok, cands: list[list[str]], doc_text: dict[str, str], k: int):
    """Token ids of every product among the first k candidates: ({item_id: position}, [ids per position])."""
    item_list = sorted({i for c in cands for i in c[:k]})
    item_pos = {i: n for n, i in enumerate(item_list)}
    return item_pos, tok([doc_text[i] for i in item_list], add_special_tokens=False, verbose=False)["input_ids"]


def _score_pairs(model: CrossEncoder, q_ids: list[list[int]], p_ids: list[list[int]],
                 pairs: list[tuple[int, int, int, int]], batch_size: int, desc: str = "Scoring") -> torch.Tensor:
    """Scores of (query index, product index, kept query tokens, kept product tokens) pairs, in the order given.
    Pairs are scored sorted by length so each batch needs little padding (bf16 autocast, as in training)."""
    tok = model.tokenizer
    order = np.argsort([-(a + b) for _, _, a, b in pairs], kind="stable")
    cls, sep, pad = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    scores = torch.empty(len(pairs))
    model.eval()
    with autocast_ctx(), torch.inference_mode():
        for s in tqdm(range(0, len(order), batch_size), desc=desc, unit="batch"):
            idx = order[s:s + batch_size]
            width = max(pairs[j][2] + pairs[j][3] for j in idx) + 3
            ids = torch.full((len(idx), width), pad, dtype=torch.long)
            types = torch.zeros((len(idx), width), dtype=torch.long)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            for row, j in enumerate(idx):
                qi, pi, a, b = pairs[j]
                seq = [cls] + q_ids[qi][:a] + [sep] + p_ids[pi][:b] + [sep]
                ids[row, :len(seq)] = torch.tensor(seq)
                types[row, a + 2:len(seq)] = 1
                mask[row, :len(seq)] = 1
            batch = {"input_ids": ids, "token_type_ids": types, "attention_mask": mask, "modality": "text"}
            out = model(batch_to_device(batch, model.device))["scores"].float()
            if model.activation_fn is not None:
                out = model.activation_fn(out)
            scores[torch.from_numpy(idx)] = out.view(-1).cpu()
    return scores


def pair_lengths(n1: int, n2: int, budget: int) -> tuple[int, int]:
    """Tokens kept from each side of a pair: the Hugging Face fast tokenizer's `longest_first` rule.

    If both fit, both are kept. Otherwise the shorter side is kept whole and the longer side fills the rest,
    unless the shorter side is itself over half the budget: then each side gets half.
    """
    if n1 + n2 <= budget:
        return n1, n2
    short, long_, swap = (n2, n1, True) if n1 > n2 else (n1, n2, False)
    long_ = short if short > budget else max(short, budget - short)
    if short + long_ > budget:
        short, long_ = budget // 2, budget // 2 + budget % 2
    a, b = (long_, short) if swap else (short, long_)
    return min(a, n1), min(b, n2)


def cached_ce_scores(path, load_model, stamp: str, queries: list[dict], cands: list[list[str]],
                     doc_text: dict[str, str], k: int, batch_size: int = 128,
                     max_words: int | None = None, per_review: bool = False) -> torch.Tensor:
    """Cross-encoder scores from `path` if they were made by the model `stamp` for exactly these candidates;
    otherwise computed with `load_model()` (called only when needed) and saved. `per_review`: each review scored
    alone (`review_ce_scores`, (num_queries, 5, k); `max_words` does not apply)."""
    items = [c[:k] for c in cands]
    if path.exists():
        cache = torch.load(path)
        if cache["items"] == items and cache.get("ce") == stamp and cache.get("per_review", False) == per_review:
            return cache["scores"]
        print(f"{path.name}: candidates or cross-encoder changed, re-scoring")
    if per_review:
        s = review_ce_scores(load_model(), queries, cands, doc_text, k, batch_size)
    else:
        s = ce_scores(load_model(), queries, cands, doc_text, k, batch_size, max_words)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"items": items, "scores": s, "ce": stamp, "per_review": per_review}, path)
    return s


def _zscore(x: torch.Tensor) -> torch.Tensor:
    """Standardise each row (one query's candidates) so scores from different models are comparable."""
    return (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-6)


def fuse_multi(cands: list[list[str]], scores: list[torch.Tensor], weights: list[float], k: int) -> list[list[str]]:
    """Re-rank each query's first k candidates by sum_i weights[i] * z(scores[i]) (z: standardised per query)."""
    fused = sum(w * _zscore(s[:, :k]) for s, w in zip(scores, weights) if w)
    order = fused.argsort(dim=1, descending=True).tolist()
    return [[c[j] for j in row] for c, row in zip(cands, order)]


def weight_grid(n: int, step: float = 0.1) -> list[tuple[float, ...]]:
    """All n-tuples of non-negative weights in multiples of `step` that sum to 1."""
    units = round(1 / step)

    def parts(left, slots):
        if slots == 1:
            yield (left,)
            return
        for i in range(left + 1):
            for rest in parts(left - i, slots - 1):
                yield (i,) + rest
    return [tuple(round(u * step, 2) for u in p) for p in parts(units, n)]


def fuse_rank(cands: list[list[str]], ce: torch.Tensor, dense: torch.Tensor, k: int, w_dense: float) -> list[list[str]]:
    """Re-rank each query's first k candidates by (1 - w) * z(cross-encoder) + w * z(retriever score).

    w_dense = 0 is the cross-encoder alone; w_dense = 1 keeps the retriever's order.
    """
    return fuse_multi(cands, [ce, dense], [1 - w_dense, w_dense], k)


def rerank(model: CrossEncoder, queries: list[dict], cands: list[list[str]], doc_text: dict[str, str], k: int,
           batch_size: int) -> list[list[str]]:
    """Re-order each query's top-k candidates by cross-encoder score alone; returns k item_ids per query."""
    scores = ce_scores(model, queries, cands, doc_text, k, batch_size)
    return [[c[j] for j in row] for c, row in zip(cands, scores.argsort(dim=1, descending=True).tolist())]
