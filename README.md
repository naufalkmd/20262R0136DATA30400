# DATA304 Final Project: Which Product Are These Reviews About?

Given five reviews of the same product, rank the 10 most likely products from a catalog of 50,000 (metric: Recall@10).

## Setup

```bash
conda create -n data304 python=3.11 -y
conda activate data304
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Data

Download the provided dataset and place these files in `data/raw/`:

- `catalog.json`
- `train_gold.json`
- `test_queries.json`
- `category_taxonomy.txt`

## Reproducing the final submission

_To be completed: a single script (`run.sh`) that reproduces the best Kaggle score._

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Pipeline code |
| `notebooks/` | Exploration |
| `experiments/log.md` | One line per run: method, settings, validation and Kaggle Recall@10 |
| `findings.md` | What worked, what didn't, and why |
| `reports/figures/` | Figures for the report |
| `docs/` | Research notes |
| `data/raw/` | Provided dataset (not tracked, read-only) |
| `data/processed/` | Cached indexes and embeddings (not tracked, regenerable) |
| `outputs/` | Models and submission files (not tracked) |
