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

From the repository root, with the data in `data/raw/` and the environment active (or `PYTHON=/path/to/python` added to the command). Both ways write the final submission to `outputs/submissions/final-ltr/<id>_final.csv`.

### Fast: with the trained models (about 80 minutes on one RTX 5070)

1. Download `data304_models.zip` (about 0.6 GB) from **[Google Drive](DRIVE_LINK)**. SHA-256: `ZIP_SHA256`.
2. Run:

   ```bash
   MODELS_ZIP=path/to/data304_models.zip STUDENT_ID=<your id> bash run.sh
   ```

`run.sh` unpacks the fine-tuned e5 retriever, both fine-tuned cross-encoders and the out-of-fold scores from `04_crossfit` into `outputs/` (checking every file's checksum), then runs only `05_final`: candidate retrieval, cross-encoder scoring, training the LightGBM combiner and ranking. It ends by comparing the new submission with the one packed in the zip, which is the file uploaded to Kaggle. The zip was made after a full run with `python -m src.release pack`.

### Full: retrain every model (about 12 hours on one RTX 5070)

```bash
STUDENT_ID=<your id> bash run.sh
```

`run.sh` executes the pipeline notebooks in order (`notebooks/01_*.ipynb`, ...) and writes one submission per method to `outputs/submissions/<run>/<id>_final.csv`. Each notebook can also be run interactively; validation Recall@10 is printed and saved to `outputs/metrics/`.

| Notebook | Step |
| --- | --- |
| `01_bm25` | BM25 baseline |
| `02_dense` | e5-base-v2: zero-shot and fine-tuned, run twice by `run.sh` (round 1; round 2 retrains it with hard negatives from round 1's rankings, 3 passes, and is the retriever of every later step) |
| `03_rerank` | cross-encoder re-ranker, run twice by `run.sh` (6-layer and 12-layer MiniLM) |
| `04_crossfit` | the e5 + cross-encoder stack retrained on 5 folds of the training queries, to score each fold out of fold |
| `05_final` | LightGBM LambdaRank over all signals → final submission |

`04_crossfit` dominates the run time (about 100 minutes per fold on one RTX 5070; a finished fold is skipped on a rerun). `run.sh` retrains every model, so a full run takes about 12 hours.

## Repository layout

| Path                            | Contents                                                            |
| ------------------------------- | ------------------------------------------------------------------- |
| `notebooks/01_*.ipynb`, ...   | Pipeline stages, run in order by `run.sh`                         |
| `notebooks/9*_*.ipynb`        | Analysis of saved runs (e.g. `90_error_analysis.ipynb`)           |
| `src/`                        | Shared code imported by the notebooks; `src/release.py` packs and unpacks the trained models |
| `run.sh`, `environment.yml` | Reproduction script and conda environment                           |
| `experiments/log.md`          | One line per run: method, settings, validation and Kaggle Recall@10 |
| `docs/`                       | Local research notes and course material (not tracked)              |
| `data/raw/`                   | Provided dataset (not tracked, read-only)                           |
| `outputs/`                    | Predictions, models and submission files (not tracked, regenerable) |
