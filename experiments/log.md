# Experiment log

One row per run, newest at the bottom. Validation = local Recall@10 on the held-out split of `train_gold.json`; Kaggle = public leaderboard Recall@10 (blank if not submitted).

| Date | Run | Method | Key settings | Val R@10 | Kaggle R@10 | Notes (what we learned) |
|---|---|---|---|---|---|---|
| 2026-10-25 | bm25-v1 | BM25 (bm25s), 5 reviews joined as one query; product = title + store + features + description | k1=1.5, b=0.75, English stopwords, no stemming | 0.3330 | 0.3627 | R@100 = 0.694 (CPU) / 0.6935 (CUDA, tie order) |
| 2026-11-13 | dense-e5basev1 | Dense retrieval, zero-shot `intfloat/e5-base` (E5; training data listed in its paper, Table 9), five reviews joined into one query | max_len 512, fp16, cosine, "query:"/"passage:" prefixes | 0.4245 | | R@100 0.762; dev 0.417 |
| 2026-11-13 | dense-e5basev1-ft-r2-p3 | E5 fine-tuned contrastively in two rounds: round 1 (1 pass, hard negatives from the zero-shot model's ranks 3–29) gives 0.588; round 2 retrains from the pretrained weights with negatives from the round-1 model, 3 passes with a fresh negative each | CachedMNRL, batch 128 (mini 16), lr 2e-5; `NEG_FROM=dense-e5basev1-ft FT_PASSES=3` | 0.6730 | | R@100 0.9365; dev 0.653 / 0.933. The retriever of every later step |
| 2026-11-13 | dense-contriever-msmarco-ft-r2-p3 | `facebook/contriever-msmarco` (the course P4 retriever; data documented in its paper) with the same two rounds, no prefixes | `DENSE_MODEL=facebook/contriever-msmarco` …; zero-shot 0.3945, round 1 0.5825 | 0.6490 | | R@100 0.931; dev 0.641 / 0.935. vs E5 v1: held-out R@10 −0.024 [−0.040, −0.0075] (McNemar p=0.0055), R@1 −0.025 (p=0.003), dev −0.012. **E5 v1 chosen** as the retriever |
