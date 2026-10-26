#!/usr/bin/env bash
# Reproduces the final Kaggle submission by executing the pipeline notebooks in order.
# Usage (from the repository root, with the data in data/raw/):
#   STUDENT_ID=<your id> bash run.sh                        # uses `python` of the active environment
#   STUDENT_ID=<your id> PYTHON=/path/to/python bash run.sh  # or point to the environment's Python
set -euo pipefail

PYTHON="${PYTHON:-python}"
export SUBMIT=1
export STUDENT_ID="${STUDENT_ID:-2024320084}"

if ! "$PYTHON" -c "import nbconvert, torch, bm25s, sentence_transformers" 2>/dev/null; then
    echo "ERROR: '$PYTHON' is missing nbconvert/torch/bm25s/sentence-transformers. Activate the project environment" >&2
    echo "       (conda activate data304) or set PYTHON=/path/to/that/env/python." >&2
    exit 1
fi
echo "python: $("$PYTHON" -c 'import sys; print(sys.executable)')"

cd notebooks
for nb in 01_bm25.ipynb 02_dense.ipynb 03_rerank.ipynb 04_final.ipynb; do   # pipeline notebooks, in order (90_* analysis notebooks are not part of the run)
    echo "== running $nb"
    "$PYTHON" -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 "$nb"
done

echo "submissions (one per method):"
ls ../outputs/submissions/*/"${STUDENT_ID}_final.csv"
