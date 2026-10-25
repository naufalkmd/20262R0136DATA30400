# Research Notes: Methods That Have Worked

Brainstorming reference for the final project: given 5 reviews of one product, return the top 10 product IDs from a catalog of 50,000 (scored by Recall@10). See [final_project.md](assignment/final_project.md) for the assignment.

**Legend**
- ✅ Number checked against the paper (read during research)
- 📖 Well-known result, described qualitatively; check the paper before quoting a number in the report
- ⚠️ Rule risk under our honor code

---

## 1. Directly related work (review → product)

### 1.1 BLaIR / Amazon-C4 (Hou et al., 2024, UCSD)
- **Paper:** [Bridging Language and Items for Retrieval and Recommendation](https://arxiv.org/abs/2403.03952)
- **Task:** Amazon-C4. Real 5-star reviews (≥ 100 characters) are rewritten by ChatGPT into "complex context" queries, and the reviewed item is the target. → Almost our task, but with one review per query instead of five.
- **Method:**
  - Dense dual encoder (RoBERTa base/large).
  - Contrastive loss between a review and its item's metadata, with **in-batch negatives**, temperature τ = 0.05.
  - Small auxiliary MLM loss (λ = 0.1).
- **Effect (NDCG@100, Amazon-C4, all domains)** ✅

  | Model | NDCG@100 |
  |---|---|
  | BM25 | 0.00 |
  | RoBERTa-base (not trained for retrieval) | 0.25 |
  | SimCSE-large | 5.05 |
  | BLaIR-base | 14.46 |
  | BLaIR-large | 17.18 |

- **Takeaways:**
  - BM25 collapses on long, chatty review text.
  - A raw pretrained model without retrieval training is useless.
  - **Contrastive review ↔ metadata training is what makes the difference.**
- ⚠️ BLaIR checkpoints are trained on Amazon data → **forbidden**. Copy the method, not the model.
- Our dataset is likely drawn from their [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) corpus. Downloading any of it is also **forbidden** (no outside data).

### 1.2 Domain-Adaptive Dense Retrieval (Pandey, 2026)
- **Paper:** [Domain-Adaptive and Scalable Dense Retrieval for Content-Based Recommendation](https://arxiv.org/abs/2602.00899)
- **Task:** review text as the query → retrieve the item title from 826,402 Amazon Fashion items. → The closest published setup to ours.
- **Method:**
  - Two-tower bi-encoder.
  - **Multiple Negatives Ranking Loss** (in-batch contrastive), trained on 50,000 review → metadata pairs, max length 500 tokens.
  - FAISS HNSW index.
- **Effect:** ✅ **Recall@10: BM25 0.26 → fine-tuned bi-encoder 0.66.**
- **Takeaway:** even a small fine-tuning set (50k pairs; we have 20k instances × 5 reviews = 100k review–item pairs) gives a large jump.

---

## 2. General retrieval techniques that transfer

### 2.1 BM25 (sparse baseline): required in the report
- **Why it can still help here:** reviews often mention **brand names, model numbers, sizes and distinctive words** ("Hawaiian", "70 × 72") that dense models blur.
- **Ideas to try:**
  - Index fields separately (title vs. features vs. description) and weight them (BM25F-style).
  - Query = all 5 reviews joined vs. each review separately with fused results.
  - Tune `k1` and `b` on a validation split of `train_gold.json`.

### 2.2 Dense Passage Retrieval (DPR): Karpukhin et al., 2020 📖
- **Paper:** [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906)
- **Method:** a bi-encoder trained with in-batch negatives **plus one BM25 hard negative** per query.
- **Effect:** beat BM25 by a large margin on top-20 retrieval accuracy. Adding the BM25 hard negative was one of the most effective ingredients in their ablations.
- **For us:** hard negatives = products that BM25 ranks high but are wrong (e.g. other shower curtains).

### 2.3 ANCE: Xiong et al., 2020 📖
- **Paper:** [Approximate Nearest Neighbor Negative Contrastive Learning for Dense Text Retrieval](https://arxiv.org/abs/2007.00808)
- **Method:** take hard negatives from the **dense model's own** current index and refresh them during training.
- **Effect:** better than DPR-style BM25 negatives.
- **For us:**
  1. Train round 1.
  2. Mine top-ranked wrong products with the round-1 model.
  3. Train round 2.

  Cheap, and gives a good ablation row.

### 2.4 Sentence-BERT and modern embedding models 📖
- **Sentence-BERT:** [Reimers & Gurevych, 2019](https://arxiv.org/abs/1908.10084). The standard library (`sentence-transformers`) includes `MultipleNegativesRankingLoss`.
- **Strong general embedders:** [E5](https://arxiv.org/abs/2212.03533), [BGE](https://arxiv.org/abs/2309.07597). Good starting checkpoints before fine-tuning.
- ⚠️ **Check every model card's training data.** Several popular sentence-transformers / embedding models list Amazon reviews or Amazon QA in their training mix. Using one would break the rule ("not fine-tuned on Amazon product data"). Record the check in the report.

### 2.5 Cross-encoder re-ranking: monoBERT (Nogueira & Cho, 2019) 📖
- **Paper:** [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085)
- **Method:** feed `[review(s)] [SEP] [product text]` into BERT together, output a relevance score, and re-rank the top-k from the first stage.
- **Effect:** large gains over BM25 on MS MARCO. It became the standard "retrieve then re-rank" setup.
- **For us:**
  - This covers the **"fine-tuning with learning-to-rank"** requirement.
  - Losses: pointwise (binary cross-entropy), pairwise (margin), or listwise (softmax over 1 positive + n negatives).
  - **Recall@10 only counts the top 10**, so a re-ranker over the top 100–200 can directly lift the score, as long as stage 1 has high Recall@100.

### 2.6 Two-stage entity linking: BLINK (Wu et al., EMNLP 2020) 📖
- **Paper:** [Scalable Zero-shot Entity Linking with Dense Entity Retrieval](https://arxiv.org/abs/1911.03814)
- **Pipeline:** bi-encoder retrieves candidates → cross-encoder re-ranks.
- **Why it matters for us:** structurally identical to our problem (text → one entity out of many).
- **Bonus finding:** much of the cross-encoder's gain can be **distilled** back into the bi-encoder.

### 2.7 Reciprocal Rank Fusion (RRF): Cormack et al., 2009 📖
- **Paper:** [Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
- **Formula:** `score(d) = Σ_rankers 1 / (k + rank(d))`, with `k = 60`.
- **Effect:** a simple, training-free fusion that often beats every individual ranker.
- **For us, two uses:**
  1. **Hybrid:** fuse BM25 and dense rankings.
  2. **Multi-review:** fuse the 5 per-review rankings into one.

### 2.8 Product search benchmark: Amazon ESCI (Reddy et al., 2022) 📖
- **Paper:** [Shopping Queries Dataset](https://arxiv.org/abs/2206.06588)
- **Relevance:** shows the product-text fields typically used (title, brand, bullet points, description) and cross-encoder baselines for e-commerce ranking. Useful for **how to format product metadata** as one text.
- ⚠️ Read for ideas only. The dataset is Amazon data → **do not use**.

---

## 3. Our open design questions (brainstorm)

| # | Question | Options | How to decide |
|---|---|---|---|
| 1 | How do we use the **5 reviews**? | (a) join into one query · (b) mean of 5 embeddings · (c) RRF over 5 rankings · (d) max score | Ablation table on validation Recall@10 |
| 2 | How do we **represent a product**? | title only · title + store + features · + description (truncated) | Ablation; watch empty fields |
| 3 | **Stage 1** retriever | BM25 · dense · hybrid (RRF or weighted sum) | Measure **Recall@100/200**, not only @10 |
| 4 | **Training data** for dense | 20k instances → 100k (review, item) pairs or 20k (5-review, item) pairs | Try both |
| 5 | **Negatives** | in-batch only · + BM25 hard · + self-mined (ANCE) | Ablation rows |
| 6 | **Stage 2** re-ranker | cross-encoder (pointwise / listwise) · LightGBM LambdaMART on features (BM25 score, dense score, category match) | Required: at least one learning-to-rank result |
| 7 | **Category taxonomy** | predict the category from reviews → boost/filter products of that category | Catalog has no category labels: infer item categories from the `train_gold` items |
| 8 | **Test reviews** (allowed for training) | unsupervised domain adaptation, e.g. contrastive pre-training on review text; pseudo-labels (self-training) from confident predictions | Later improvement |
| 9 | **GPT-4o mini** (≤ 1,000 calls, **no review text**) | enrich/clean **product metadata** only (e.g. a short summary of a product with an empty description) | Low priority; log all prompts and outputs |

## 4. Suggested experiment order (→ results table)

1. BM25 (concatenated reviews) → baseline Recall@10
2. Off-the-shelf dense (zero-shot) → shows why fine-tuning is needed
3. Fine-tuned dense (in-batch negatives)
4. \+ BM25 hard negatives
5. Hybrid BM25 + dense (RRF)
6. \+ Cross-encoder / LTR re-ranker on the top-k → likely the final model
7. Multi-review aggregation variants (Question 1) as ablations
8. \+ Category signal, self-training (if time allows)

**Validation:** hold out about 2,000 instances of `train_gold.json` and compute Recall@10 locally. Kaggle's public leaderboard confirms the result, and the report must list Kaggle scores.

## 5. Rule checklist (from the honor code)

- [ ] No outside data, including Amazon Reviews 2023 or ESCI
- [ ] Every pretrained model checked: **not fine-tuned on Amazon product data** (BLaIR ✗)
- [ ] No review text, summaries or paraphrases sent to any external LLM
- [ ] ≤ 1,000 GPT-4o mini calls; prompts and outputs saved as files
- [ ] Seeds fixed (`random`, `numpy`, `torch`, `torch.cuda`)
