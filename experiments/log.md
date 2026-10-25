# Experiment log

One row per run, newest at the bottom. Validation = local Recall@10 on the held-out split of `train_gold.json`; Kaggle = public leaderboard Recall@10 (blank if not submitted).

| Date | Run | Method | Key settings | Val R@10 | Kaggle R@10 | Notes |
|---|---|---|---|---|---|---|
| 2026-10-25 | bm25-v1 | BM25 (bm25s), 5 reviews joined as one query; product = title + store + features + description | k1=1.5, b=0.75, English stopwords, no stemming | 0.3330 | 0.3627 | R@100 = 0.694 (CPU) / 0.6935 (CUDA, tie order) |
