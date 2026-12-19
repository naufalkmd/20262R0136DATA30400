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

| Path                            | Contents                                                                                               |
| ------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `notebooks/01_*.ipynb`, ...   | Pipeline stages, run in order by `run.sh`                                                            |
| `notebooks/9*_*.ipynb`        | Analysis of saved runs (`91_case_study.ipynb`: one query's reviews and ranked products side by side) |
| `src/`                        | Shared code imported by the notebooks; `src/release.py` packs and unpacks the trained models         |
| `run.sh`, `environment.yml` | Reproduction script and conda environment                                                              |
| `experiments/log.md`          | One line per run: method, settings, validation and Kaggle Recall@10                                    |
| `docs/`                       | Local research notes and course material (not tracked)                                                 |
| `data/raw/`                   | Provided dataset (not tracked, read-only)                                                              |
| `outputs/`                    | Predictions, models and submission files (not tracked, regenerable)                                    |
