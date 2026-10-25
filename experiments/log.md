# Experiment log

One row per run, newest at the bottom. Validation = local Recall@10 on the held-out split of `train_gold.json`; Kaggle = public leaderboard Recall@10 (blank if not submitted).

| Date | Run | Method | Key settings | Val R@10 | Kaggle R@10 | Notes (what we learned) |
|---|---|---|---|---|---|---|
| 2026-10-25 | bm25-v1 | BM25 (bm25s), 5 reviews joined as one query; product = title + store + features + description | k1=1.5, b=0.75, English stopwords, no stemming | 0.3330 | 0.3627 | R@100 = 0.694 (CPU) / 0.6935 (CUDA, tie order) |
| 2026-10-25 | dense-e5base-join | Dense retrieval, zero-shot `intfloat/e5-base-v2`; 5 reviews joined into one query text | max_len 512, fp16, cosine, "query:"/"passage:" prefixes | 0.5105 | | R@100 = 0.844. Joining beats averaging by +0.07 |
| 2026-10-25 | dense-e5base-mean | Same model; each review encoded alone, 5 vectors averaged | as above | 0.4360 | | R@100 = 0.799. Ablation for the join-vs-mean choice |
| 2026-10-25 | rerank-minilm-pointwise | e5 top-100 → cross-encoder `ms-marco-MiniLM-L6-v2` fine-tuned on 17k training queries (learning to rank), cross-encoder score alone | pointwise BCE, pos_weight 7, 7 hard negatives from e5 top-30, 1 epoch, lr 2e-5, batch 32, max_len 512, early stopping on 1k dev queries | 0.5165 | | Dev nDCG@10 0.18 → 0.36 but only +0.006 over e5: the re-ranker alone barely beats the retriever |
| 2026-10-25 | rerank-minilm-pointwise-fused | Same, final score = 0.7·z(cross-encoder) + 0.3·z(e5) per query | k=100, w=0.3 chosen on dev (dev R@10 0.593) | 0.5905 | | +0.08 over e5: the two models make different mistakes. k=50 would cost ~0.006 |
