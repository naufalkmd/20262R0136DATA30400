# Experiment log

One row per run, newest at the bottom. Validation = local Recall@10 on the held-out split of `train_gold.json`; Kaggle = public leaderboard Recall@10 (blank if not submitted).

| Date | Run | Method | Key settings | Val R@10 | Kaggle R@10 | Notes (what we learned) |
|---|---|---|---|---|---|---|
| 2026-10-25 | bm25-v1 | BM25 (bm25s), 5 reviews joined as one query; product = title + store + features + description | k1=1.5, b=0.75, English stopwords, no stemming | 0.3330 | 0.3627 | R@100 = 0.694 (CPU) / 0.6935 (CUDA, tie order) |
| 2026-10-25 | dense-e5base-join | Dense retrieval, zero-shot `intfloat/e5-base-v2`; 5 reviews joined into one query text | max_len 512, fp16, cosine, "query:"/"passage:" prefixes | 0.5105 | | R@100 = 0.844. Joining beats averaging by +0.07 |
| 2026-10-25 | dense-e5base-mean | Same model; each review encoded alone, 5 vectors averaged | as above | 0.4360 | | R@100 = 0.799. Ablation for the join-vs-mean choice |
| 2026-10-25 | rerank-minilm-pointwise | e5 top-100 → cross-encoder `ms-marco-MiniLM-L6-v2` fine-tuned on 17k training queries (learning to rank), cross-encoder score alone | pointwise BCE, pos_weight 7, 7 hard negatives from e5 top-30, 1 epoch, lr 2e-5, batch 32, max_len 512, early stopping on 1k dev queries | 0.5165 | | Dev nDCG@10 0.18 → 0.36 but only +0.006 over e5: the re-ranker alone barely beats the retriever |
| 2026-10-25 | rerank-minilm-pointwise-fused | Same, final score = 0.7·z(cross-encoder) + 0.3·z(e5) per query | k=100, w=0.3 chosen on dev (dev R@10 0.593) | 0.5905 | | +0.08 over e5: the two models make different mistakes. k=50 would cost ~0.006 |
| 2026-10-26 | dense-e5base-ft-join | e5-base-v2 fine-tuned on 17k training queries (contrastive, in-batch + 1 hard negative), 5 reviews joined | CachedMNRL, batch 128 (mini 16), 1 epoch, lr 2e-5, hard negative from zero-shot ranks 3–29, early stopping on 1k dev queries | 0.5935 | | +0.083 over zero-shot; R@100 0.844 → 0.910. Alone it matches zero-shot e5 + re-ranker (0.5905) |
| 2026-10-26 | dense-e5base-ft-mean | Same model, 5 review vectors averaged | as above | 0.4230 | | Averaging got slightly worse (zero-shot 0.436): the model was trained on the joined format |
| 2026-10-26 | rerank-minilm-pointwise-ftret | Fine-tuned e5 top-100 → same cross-encoder (trained on zero-shot e5's negatives), cross-encoder score alone | as rerank-minilm-pointwise | 0.4730 | | Worse than the retriever alone (0.5935): the cross-encoder's training negatives no longer match the new candidates |
| 2026-10-26 | rerank-minilm-pointwise-ftret-fused | Fine-tuned e5 top-100 → cross-encoder, fused 0.4·z(CE) + 0.6·z(e5) | k=100, w=0.6 chosen on dev (dev R@10 0.623) | 0.6240 | | Best so far. Candidate recall@100 0.910 (@50 0.841, @30 0.761) |
