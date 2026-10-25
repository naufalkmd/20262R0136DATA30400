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

From the repository root, with the data in `data/raw/`:

```bash
STUDENT_ID=<your id> bash run.sh
```

`run.sh` executes the pipeline notebooks in order (`notebooks/01_*.ipynb`, ...) and writes `outputs/<id>_final.csv`. Each notebook can also be run interactively; validation Recall@10 is printed and saved to `outputs/metrics/`.

## Repository layout

| Path                            | Contents                                                            |
| ------------------------------- | ------------------------------------------------------------------- |
| `notebooks/01_*.ipynb`, ...   | Pipeline stages, run in order by `run.sh`                         |
| `notebooks/9*_*.ipynb`        | Analysis of saved runs (e.g. `90_error_analysis.ipynb`)           |
| `src/`                        | Shared code imported by the notebooks                               |
| `run.sh`, `environment.yml` | Reproduction script and conda environment                           |
| `experiments/log.md`          | One line per run: method, settings, validation and Kaggle Recall@10 |
| `findings.md`                 | What worked, what didn't, and why                                   |
| `docs/`                       | Research notes                                                      |
| `data/raw/`                   | Provided dataset (not tracked, read-only)                           |
| `outputs/`                    | Predictions, models and submission files (not tracked, regenerable) |
