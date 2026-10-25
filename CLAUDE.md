# DATA304 final project: review-to-product retrieval

Given 5 reviews of one product, return the 10 most likely product IDs from a 50,000-product catalog. Metric: Recall@10 on Kaggle (50% of the grade); the 8-page report is the other 50%. Assignment: `docs/assignment/final_project.md`. Literature and plan: `docs/research_notes.md`.

## Environment
- Run all code with the shared conda env `ml`: `C:\Users\naufalkmd\anaconda3\envs\ml\python.exe` (torch 2.11 + CUDA 12.8, RTX 5070, 12 GB).
- `requirements.txt` lists only this project's packages, pinned. When the code starts using a new package, add it there with its installed version.

## Layout
- `src/`: pipeline code. Every entry-point script calls `set_seed()` from `src/utils.py` first.
- `notebooks/`: exploration only; reusable code moves to `src/`.
- `data/raw/`: the provided dataset, read-only. `data/processed/`: cached indexes and embeddings, regenerable. `outputs/`: models and submission CSVs. None of these are committed.
- `experiments/log.md`: add a row after every run that produces a validation or Kaggle score.
- `findings.md`: update when a result changes what we believe works.
- `reports/figures/`: figures for the report.

## Course rules (honor code: violations score zero)
- Use only the provided data. No outside data, including Amazon Reviews or ESCI.
- Pretrained models must not have been fine-tuned on Amazon product data. Check the model card before using a model and note the check in `docs/research_notes.md`.
- Never send review text, summaries or rewrites of it to any external LLM or API.
- GPT-4o mini is the only allowed external LLM, at most 1,000 calls in total; save every prompt and output to files.
- The report must compare BM25, dense retrieval and fine-tuning with learning-to-rank, using Kaggle Recall@10.

## Git
- Remote: private GitHub repo `20262R0136DATA30400` (public only after submission).
- Never commit `docs/assignment/` (course material) or anything under `data/` or `outputs/`.
- Commit only when the user asks. Suggest a commit at natural checkpoints (the extra credit needs 10+ commits).
- Before the deadline, the README "Reproducing" section and `run.sh` must reproduce the best Kaggle score from a clean clone.
