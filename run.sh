#!/usr/bin/env bash
# Reproduces the final Kaggle submission by executing the pipeline notebooks in order.
# Usage (from the repository root, with the data in data/raw/):
#   STUDENT_ID=<your id> bash run.sh                                 # full run: retrains every model (~17 h)
#   STUDENT_ID=<your id> MODELS_ZIP=<path/to/zip> bash run.sh         # fast run: the trained models from the README's
#                                                                     # download link, then only 05_final and 06
#   Either way, add PYTHON=/path/to/python to use that environment instead of the active `python`.
set -euo pipefail

PYTHON="${PYTHON:-python}"
MODELS_ZIP="${MODELS_ZIP:-}"
export SUBMIT=1
export STUDENT_ID="${STUDENT_ID:-2024320084}"
FINAL="outputs/submissions/s3-modernbert-msmarco-top30/${STUDENT_ID}_final.csv"   # written by 06_long_context

if ! "$PYTHON" -c "import nbconvert, torch, bm25s, sentence_transformers" 2>/dev/null; then
    echo "ERROR: '$PYTHON' is missing nbconvert/torch/bm25s/sentence-transformers. Activate the project environment" >&2
    echo "       (conda activate data304) or set PYTHON=/path/to/that/env/python." >&2
    exit 1
fi
echo "python: $("$PYTHON" -c 'import sys; print(sys.executable)')"

if [ -n "$MODELS_ZIP" ]; then   # unpack the trained models (checksums verified) before anything runs
    "$PYTHON" -m src.release unpack "$MODELS_ZIP"
fi

cd notebooks
run() {   # run one pipeline notebook in place (90_* analysis notebooks are not part of the pipeline)
    echo "== running $1 ${2:-}"
    env ${2:-} "$PYTHON" -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=43200 "$1"
}
if [ -z "$MODELS_ZIP" ]; then
    run 01_bm25.ipynb
    run 02_dense.ipynb                                # fine-tunes E5 v1 (intfloat/e5-base), round 1: hard negatives
                                                      # from the zero-shot E5
    run 02_dense.ipynb "NEG_FROM=dense-e5basev1-ft FT_PASSES=3"   # round 2, the retriever of every later step: E5
                                                      # retrained with hard negatives from round 1's rankings, 3 passes
    run 03_rerank.ipynb                               # cross-encoder 1: 6-layer MiniLM
    run 03_rerank.ipynb "CE_MODEL=cross-encoder/ms-marco-MiniLM-L12-v2 CE_QUERY_WORDS=260"   # cross-encoder 2: 12-layer, reviews capped
    run 04_crossfit.ipynb                             # 5-fold cross-fitted stack: honest scores for training queries (~100 min per fold)
fi
run 05_final.ipynb "STAGE1=1"                         # learned combination (stage 2); also saves its scores for stage 3
run 06_long_context.ipynb                             # long-context cross-encoder on the top 30 -> final submission
cd ..

echo "final submission: $FINAL"
if [ -n "$MODELS_ZIP" ]; then
    "$PYTHON" -m src.release compare "$FINAL"         # how closely it matches the submission packed with the models
else
    echo "all submissions (one per method):"
    ls outputs/submissions/*/"${STUDENT_ID}_final.csv"
fi
