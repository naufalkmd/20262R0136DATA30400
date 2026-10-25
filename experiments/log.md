# Experiment log

One row per run, newest at the bottom. Validation = local Recall@10 on the held-out split of `train_gold.json`; Kaggle = public leaderboard Recall@10 (blank if not submitted).

| Date | Run | Method | Key settings | Val R@10 | Kaggle R@10 | Notes (what we learned) |
|---|---|---|---|---|---|---|
| 2026-10-25 | bm25-v1 | BM25 (bm25s), 5 reviews joined as one query; product = title + store + features + description | k1=1.5, b=0.75, English stopwords, no stemming | 0.3330 | 0.3627 | R@100 = 0.694 (CPU) / 0.6935 (CUDA, tie order) |
| 2026-10-25 | dense-e5base-join | Dense retrieval, zero-shot `intfloat/e5-base-v2`; 5 reviews joined into one query text | max_len 512, fp16, cosine, "query:"/"passage:" prefixes | 0.5105 | | R@100 = 0.844. Joining beats averaging by +0.07 |
| 2026-10-25 | dense-e5base-mean | Same model; each review encoded alone, 5 vectors averaged | as above | 0.4360 | | R@100 = 0.799. Ablation for the join-vs-mean choice |
