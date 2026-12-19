# DATA304 Final Project: Which Product Are These Reviews About?

Given five reviews of the same product, rank the 10 most likely products from a catalog of 50,000 (metric: Recall@10).

## Setup

```bash
conda env create -f environment.yml
conda activate data304
```

Or with pip: `pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128` then `pip install -r requirements.txt`.

## Data

Download the provided dataset and place these files in `data/raw/`:

- `catalog.json`
- `train_gold.json`
- `test_queries.json`
- `category_taxonomy.txt`

## Reproducing the final submission

From the repository root, with the data in `data/raw/` and the environment active (or `PYTHON=/path/to/python` added to the command). Both ways write the final submission to `outputs/submissions/s3-modernbert-msmarco-top30-lce/2024320084_final.csv` (files are named after the student ID; set `STUDENT_ID` to use another).

### Fast: with the trained models (about 5.3 h on one NVIDIA L4)

1. Download `data304_models.zip` (about 1.1 GB) from **[Google Drive](https://drive.google.com/file/d/1kwnoMQRu24Lf20HP_rSg0G8jlTxPDpPr/view?usp=sharing)**. SHA-256: `3ba67b7a19770369ab2bd5cdb6a6a5603cd77c0971e1747257db20bf81b97a08`.
2. Run:

   ```bash
   MODELS_ZIP=path/to/data304_models.zip bash run.sh
   ```

`run.sh` unpacks the fine-tuned E5 retriever, both fine-tuned cross-encoders, the long-context cross-encoder and the out-of-fold scores from `04_crossfit` into `outputs/` (checking every file's checksum), then runs only `05_final` and `06_long_context`: candidate retrieval, cross-encoder scoring, training the LightGBM combiner, long-context re-scoring of the top 30 and ranking. It ends by comparing the new submission with the one packed in the zip, which is the file uploaded to Kaggle. The zip was made after a full run with `python -m src.release pack`.

### Full: retrain every model (about 20 hours; stage 3 training needs a 24 GB GPU, see below)

```bash
bash run.sh
```

`run.sh` executes the pipeline notebooks in order (`notebooks/01_*.ipynb`, ...) and writes one submission per method to `outputs/submissions/<run>/2024320084_final.csv`. Each notebook can also be run interactively; validation Recall@10 is printed and saved to `outputs/metrics/`.

| Notebook            | Step                                                                                                                                                                                                           |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `01_bm25`         | BM25 baseline                                                                                                                                                                                                  |
| `02_dense`        | E5 (`intfloat/e5-base`): zero-shot and fine-tuned, run twice by `run.sh` (round 1; round 2 retrains it with hard negatives from round 1's rankings, 3 epochs, and is the retriever of every later step) |
| `03_rerank`       | cross-encoder re-ranker, run twice by `run.sh` (6-layer and 12-layer MiniLM)                                                                                                                                 |
| `04_crossfit`     | the E5 + cross-encoder stack retrained on 5 folds of the training queries, to score each fold out of fold                                                                                                      |
| `05_final`        | LightGBM LambdaRank over all signals (stage 2); with `STAGE1=1` it also saves its scores for stage 3                                                                                                         |
| `06_long_context` | ModernBERT cross-encoder (1,536 tokens, trained with localized contrastive estimation) re-scores stage 2's top 30 → final submission                                                                                                                         |

Notebooks `01` to `05` take about 12 hours on one RTX 5070 (12 GB), most of it in `04_crossfit` (about 105 minutes per fold; a finished fold is skipped on a rerun). `06_long_context` trains the stage-3 model with localized contrastive estimation, which holds a query's eight 1,536-token pairs in memory at once: it was trained on an NVIDIA L4 (24 GB) in about 7.6 hours (278 min training, 178 min scoring). On a 12 GB GPU, run `S2_CACHED=1 bash run.sh` instead: gradient caching computes the same loss four pairs at a time, at the cost of one extra forward pass (checked on the CPU to give the same loss value; not run end to end).

**Pretrained models** (each checked against its public training-data documentation, as the course requires): `intfloat/e5-base` (E5 paper, arXiv:2212.03533, Table 9), `cross-encoder/ms-marco-MiniLM-L6-v2` and `-L12-v2` (MS MARCO), `tomaarsen/reranker-msmarco-ModernBERT-base-lambdaloss` (ModernBERT-base trained on MS MARCO).

## Repository layout

| Path | Contents |
| --- | --- |
| `run.sh`, `environment.yml`, `requirements.txt` | Reproduction script, conda environment and pinned packages |
| `notebooks/01_bm25.ipynb` ... `06_long_context.ipynb` | Pipeline stages, run in order by `run.sh` (table above) |
| `notebooks/00_aws_setup.ipynb` | Setup for the course's AWS SageMaker notebook (NVIDIA L4), where stage 3 was trained; not needed to reproduce |
| `notebooks/91_case_study.ipynb` | One held-out query's reviews and ranked products side by side, for the report's case studies (run locally) |
| `notebooks/92_ensemble.ipynb` | Ensemble of stage-3 models (tested, not used: the extra model gets weight 0) |
| `src/` | Shared code imported by the notebooks, and the analysis scripts below |
| `experiments/log.md` | One row per run: method, settings, held-out and Kaggle Recall@10, what we learned |
| `data/raw/` | Provided dataset (not tracked, read-only) |
| `outputs/` | Predictions, metrics, models and submission files (not tracked, regenerable) |

**Pipeline code in `src/`:** `data.py` (loading, held-out split, submission files), `utils.py` (seeds, Recall@10), `bm25_baseline.py`, `dense.py` (E5 retrieval and fine-tuning), `rerank.py` (cross-encoders), `ltr.py` (LambdaMART features and training), `stage2.py` (out-of-fold scores, stage 3 training and interpolation), `release.py` (packs and unpacks the trained models), `integrity_check.py` (finds model files broken by a power loss).

**Analyses for the report** (each `python -m src.<name>`; they read saved predictions or caches and print aggregates only; none is part of `run.sh`):

| Script | Report |
| --- | --- |
| `paired_tests` | Paired bootstrap intervals and McNemar tests in the results and ablation tables |
| `structure_check` | Share of training-answer products in the top ten (results table, "Share") |
| `ltr_feature_ablation` | Stage-2 feature groups removed one at a time |
| `rank_buckets`, `query_difficulty` | Where the errors are: rank of the correct product, Recall@10 by review length |
| `case_study_sheet` | Ranks after each stage for the case studies |
| `gar` | Graph-based adaptive re-ranking for stage 3 (tested, not used) |
| `construction_analysis`, `construction_postprocess`, `neighbour_similarity`, `gnn_category` | Section 5: the dataset's construction (excluding training answers: held-out 0.815 but Kaggle 0.404, not used), and the category hint |

**External LLMs:** none. No step calls an LLM API, so there are no prompt or output files to submit.
