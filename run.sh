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
run() {   # run one pipeline notebook in place (90_* analysis notebooks are not part of the pipeline)
    echo "== running $1 ${2:-}"
    env ${2:-} "$PYTHON" -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=43200 "$1"
}
run 01_bm25.ipynb
run 02_dense.ipynb                                    # fine-tunes e5 (FINETUNE=1 by default)
run 03_rerank.ipynb                                   # cross-encoder 1: 6-layer MiniLM
run 03_rerank.ipynb "CE_MODEL=cross-encoder/ms-marco-MiniLM-L12-v2 CE_QUERY_WORDS=260"   # cross-encoder 2: 12-layer, reviews capped
run 04_crossfit.ipynb                                 # 5-fold cross-fitted stack: honest scores for training queries (~70 min per fold)
run 05_final.ipynb                                    # learned combination -> final submission

echo "final submission: outputs/submissions/final-ltr/${STUDENT_ID}_final.csv"
echo "all submissions (one per method):"
ls ../outputs/submissions/*/"${STUDENT_ID}_final.csv"
