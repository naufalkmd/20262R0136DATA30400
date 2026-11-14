"""Stage 3: a long-context cross-encoder re-reads the top of the learning-to-rank (stage 2) ranking.

Stage 2 is everything before it: BM25, the fine-tuned E5, two small cross-encoders and LightGBM (05_final). Its
cross-encoders read at most 512 tokens, so the five joined reviews are cut to the first two or three. Here a
ModernBERT cross-encoder reads the reviews and the product at up to 1,536 tokens, but only for stage 2's first
`top_n` candidates (30 of 100), which keeps scoring affordable. The final order interpolates the two scores inside
that top_n: (1 - w) z(stage 2) + w z(stage 3), with w chosen on dev; the candidates below keep stage 2's order.

Unbiased tuning scores: w is chosen on dev, so stage 2's scores there must come from a model that never saw dev. For
this, 05_final (STAGE1) trains the LightGBM on the out-of-fold training queries only. For the training queries
themselves, whose stage-2 top_n supply this model's hard negatives, each fold is scored by a LightGBM trained on the
other folds (`crossfit_scores`). The cross-encoder here is trained on the training queries and scores only dev,
validation and test, so it needs no out-of-fold scoring of its own.

Names: this module, the `STAGE1` option, the `outputs/stage1/` files, `s1`/`s2` and metric keys such as
`stage2_alone_val_recall@10` predate the three-stage numbering. In them, "stage 1" is the stage-2 ranking and
"stage 2" the long-context model; they are kept because saved results and the release use them.
"""

import json
import math
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from datasets import concatenate_datasets
from sentence_transformers import CrossEncoder
from sentence_transformers.base.sampler import DefaultBatchSampler
from sentence_transformers.cross_encoder.evaluation import CrossEncoderRerankingEvaluator
from transformers import TrainerCallback

from src.data import query_text
from src.ltr import train as train_ltr
from src.rerank import _zscore, autocast_ctx, pointwise_dataset


# ---- stage 2: out-of-fold scores and their files ----

def crossfit_scores(X: np.ndarray, y: np.ndarray, fold_sizes: list[int], k: int, params: dict, rounds: int,
                    names: list[str] | None = None) -> torch.Tensor:
    """LightGBM scores for the cross-fitted training queries, (num_queries, k): each fold (rows in the order of
    `fold_sizes`, as 05_final joins 04_crossfit's files) is scored by a model trained on the other folds."""
    n = len(y) // k
    assert sum(fold_sizes) == n and len(fold_sizes) > 1, "fold sizes must cover every query"
    out = np.empty((n, k), dtype=np.float32)
    bounds = np.cumsum([0] + list(fold_sizes))
    for f in range(len(fold_sizes)):
        held = np.zeros(n, dtype=bool)
        held[bounds[f]:bounds[f + 1]] = True
        rows_out = np.repeat(held, k)
        model = train_ltr(X[~rows_out], y[~rows_out], k, params, rounds, names)
        out[held] = model.predict(X[rows_out]).reshape(-1, k)
    return torch.from_numpy(out)


def save_stage1(path: Path, queries: list[dict], cands: list[list[str]], scores: torch.Tensor, k: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"query_ids": [q["query_id"] for q in queries], "cands": [c[:k] for c in cands],
                "scores": scores.float()}, path)


def load_stage1(path: Path, n: int) -> dict:
    """Stage 2's ranking from `save_stage1`: `query_ids`, `ranked` (every candidate, best first), `top` (the first
    n) and `top_scores` (num_queries, n)."""
    d = torch.load(path)
    order = d["scores"].argsort(dim=1, descending=True, stable=True)
    ranked = [[c[j] for j in row] for c, row in zip(d["cands"], order.tolist())]
    return {"query_ids": d["query_ids"], "ranked": ranked, "top": [r[:n] for r in ranked],
            "top_scores": d["scores"].gather(1, order)[:, :n]}


# ---- ranking metrics and the score interpolation ----

def rank_report(ranked: list[list[str]], gold: list[str], ks: tuple[int, ...] = (1, 10)) -> dict:
    """Recall@k for each k, and nDCG@10 (one correct product per query: 1 / log2(1 + rank) inside the top 10)."""
    pos = [r.index(g) if g in r else None for r, g in zip(ranked, gold)]
    out = {f"recall@{k}": sum(p is not None and p < k for p in pos) / len(gold) for k in ks}
    out["ndcg@10"] = sum(1 / math.log2(p + 2) for p in pos if p is not None and p < 10) / len(gold)
    return out


def blend(top: list[list[str]], s1: torch.Tensor, s2: torch.Tensor, w: float) -> list[list[str]]:
    """The top_n candidates re-ordered by (1 - w) z(stage 2) + w z(stage 3); w = 0 keeps stage 2's order."""
    fused = (1 - w) * _zscore(s1) + w * _zscore(s2)
    order = fused.argsort(dim=1, descending=True, stable=True).tolist()
    return [[c[j] for j in row] for c, row in zip(top, order)]


def choose_weight(top: list[list[str]], s1: torch.Tensor, s2: torch.Tensor, gold: list[str],
                  grid: list[float]) -> tuple[float, dict]:
    """The interpolation weight with the best Recall@10 (ties: nDCG@10, then the smaller weight); also every weight's
    Recall@10, so the curve can be inspected."""
    curve = {w: rank_report(blend(top, s1, s2, w), gold) for w in grid}
    best = max(grid, key=lambda w: (curve[w]["recall@10"], curve[w]["ndcg@10"], -w))
    return best, {f"{w:.2f}": round(m["recall@10"], 4) for w, m in curve.items()}


# ---- training ----

class LengthGroupedBatchSampler(DefaultBatchSampler):
    """Random batches of rows with similar token counts, so a batch is padded to its own longest row and not to
    the longest of the whole dataset (pairs run from under 200 to 1,536 tokens). Rows are shuffled, cut into
    windows of `window` batches, sorted by length inside each window, and the batches are shuffled again."""

    def __init__(self, dataset, batch_size, drop_last, valid_label_columns=None, generator=None, seed=0,
                 lengths=None, window=64):
        super().__init__(dataset, batch_size=batch_size, drop_last=drop_last,
                         valid_label_columns=valid_label_columns, generator=generator, seed=seed)
        self.lengths = lengths if lengths is not None and len(lengths) == len(dataset) else None  # e.g. another dataset
        self.rows, self.window = len(dataset), window

    def __len__(self) -> int:
        return self.rows // self.batch_size if self.drop_last else math.ceil(self.rows / self.batch_size)

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        perm = torch.randperm(self.rows, generator=g).tolist()
        batches, span = [], self.batch_size * self.window
        for s in range(0, self.rows, span):
            part = perm[s:s + span]
            if self.lengths is not None:
                part.sort(key=self.lengths.__getitem__)
            batches += [part[b:b + self.batch_size] for b in range(0, len(part), self.batch_size)]
        if self.drop_last:
            batches = [b for b in batches if len(b) == self.batch_size]
        for j in torch.randperm(len(batches), generator=g).tolist():
            yield batches[j]


class AutocastRerankingEvaluator(CrossEncoderRerankingEvaluator):
    """The re-ranking evaluator under bf16 autocast also when the trainer calls it: the precision the final scoring
    uses, and about twice as fast as full precision on long pairs."""

    def __call__(self, *args, **kwargs):
        with autocast_ctx():
            return super().__call__(*args, **kwargs)


class ProgressFile(TrainerCallback):
    """Writes the trainer's log (step, loss, dev metric, seconds) to a JSON file as it grows: progress can be
    followed, and the dev curve read early, without opening the notebook."""

    def __init__(self, path: Path, keep: bool = False, start: dict | None = None):
        self.path, self.t0 = path, time.time()
        self.rows = json.loads(path.read_text()) if keep and path.exists() else []   # keep: a resumed run adds rows
        if start and not self.rows:   # e.g. the dev metric before any training
            self.rows.append({"step": 0, "seconds": 0, **start})
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.rows))

    def on_log(self, args, state, control, logs=None, **kwargs):
        keep = {k: round(v, 5) for k, v in (logs or {}).items() if isinstance(v, (int, float))}
        gpu = {"gpu_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)} if torch.cuda.is_available() else {}
        self.rows.append({"step": state.global_step, "of": state.max_steps, "seconds": round(time.time() - self.t0),
                          **keep, **gpu})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.rows))


def pair_lengths(tokenizer, dataset, max_len: int) -> list[int]:
    """Token count of each (query, text) row, capped at max_len; every distinct text is tokenised once."""
    def counts(texts):
        distinct = sorted(set(texts))
        n = [len(x) for x in tokenizer(distinct, add_special_tokens=False, verbose=False)["input_ids"]]
        return dict(zip(distinct, n))
    q, t = counts(dataset["query"]), counts(dataset["text"])
    return [min(q[a] + t[b] + 3, max_len) for a, b in zip(dataset["query"], dataset["text"])]


def train_long_ce(base: str, train_q: list[dict], dev_q: list[dict], train_top: list[list[str]],
                  dev_top: list[list[str]], doc_text: dict[str, str], out_dir: Path, run_name: str, *,
                  max_len: int = 1536, num_neg: int = 7, passes: int = 2, lr: float = 3e-5, batch: int = 4,
                  accumulate: int = 4, patience: int = 4, progress: Path | None = None, smoke: bool = False) -> dict:
    """Fine-tune `base` as a cross-encoder on (reviews, product) pairs: per training query the correct product and
    `num_neg` wrong ones drawn from stage 2's top_n (`train_top`), a fresh draw in each of the `passes`. Binary
    cross-entropy as for the small cross-encoders; the best checkpoint by dev re-ranking nDCG@10 (stage 2's top_n
    of `dev_q`, checked 10 times; training stops after `patience` checks without a new best) is saved to out_dir/final (not in a smoke run: one step, nothing saved).

    Small batches (`batch` rows, gradients accumulated over `accumulate` of them) keep 1,536-token pairs inside
    12 GB. An interrupted run resumes from its last checkpoint in out_dir. Returns the dev metric before and
    after, the minutes of this session and the share of training pairs longer than max_len."""
    from sentence_transformers import CrossEncoderTrainer, CrossEncoderTrainingArguments
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss
    from transformers import EarlyStoppingCallback

    pool = len(train_top[0])
    train_ds = concatenate_datasets([pointwise_dataset(train_q, train_top, doc_text, pool, num_neg, seed=42 + p)
                                     for p in range(passes)])
    model = CrossEncoder(base, num_labels=1, max_length=max_len)
    lengths = pair_lengths(model.tokenizer, train_ds, max_len)
    loss_fn = BinaryCrossEntropyLoss(model, pos_weight=torch.tensor(float(num_neg)))
    samples = [{"query": query_text(q), "positive": [doc_text[q["item_id"]]], "documents": [doc_text[i] for i in c]}
               for q, c in zip(dev_q, dev_top)]   # a correct product outside the top_n counts as not found
    evaluator = AutocastRerankingEvaluator(samples=samples, batch_size=32, name="dev-rerank", always_rerank_positives=False,
                                           show_progress_bar=False, write_csv=False)
    before = evaluator(model)[evaluator.primary_metric]  # also sets the name_ prefix on primary_metric
    args = CrossEncoderTrainingArguments(
        output_dir=str(out_dir), num_train_epochs=1, max_steps=1 if smoke else -1,
        per_device_train_batch_size=batch, gradient_accumulation_steps=accumulate, per_device_eval_batch_size=32,
        learning_rate=lr, weight_decay=0.01, warmup_steps=0.1, lr_scheduler_type="linear",
        bf16=torch.cuda.is_available(), batch_sampler=partial(LengthGroupedBatchSampler, lengths=lengths),
        eval_strategy="steps", eval_steps=0.1, save_strategy="steps", save_steps=0.1, save_total_limit=2,
        logging_steps=0.01, logging_first_step=True, load_best_model_at_end=True,
        metric_for_best_model=f"eval_{evaluator.primary_metric}", greater_is_better=True, report_to="none",
        run_name=run_name, seed=42)
    resume = not smoke and any(Path(out_dir).glob("checkpoint-*"))
    callbacks = [EarlyStoppingCallback(early_stopping_patience=patience)] + ([ProgressFile(progress, resume, {f"eval_{evaluator.primary_metric}": round(before, 5)})] if progress else [])
    trainer = CrossEncoderTrainer(model=model, args=args, train_dataset=train_ds, loss=loss_fn, evaluator=evaluator,
                                  callbacks=callbacks)
    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume)
    minutes = (time.time() - t0) / 60
    after = evaluator(model)[evaluator.primary_metric]
    if not smoke:
        model.save_pretrained(str(Path(out_dir) / "final"))
    del model, trainer
    torch.cuda.empty_cache()
    return {"metric": evaluator.primary_metric, "before": before, "after": after, "minutes": minutes,
            "resumed": resume, "train_rows": len(train_ds),
            "pairs_over_max_len": sum(n >= max_len for n in lengths) / len(lengths),
            "mean_pair_tokens": sum(lengths) / len(lengths)}
