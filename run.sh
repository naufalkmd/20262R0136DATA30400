#!/usr/bin/env bash
# Reproduces the final Kaggle submission by executing the pipeline notebooks in order.
# Usage: STUDENT_ID=<your id> bash run.sh   (from the repository root, with the data in data/raw/)
set -euo pipefail

export SUBMIT=1
export STUDENT_ID="${STUDENT_ID:-studentID}"

cd notebooks
for nb in 01_bm25.ipynb; do   # pipeline notebooks, in order (90_* analysis notebooks are not part of the run)
    echo "== running $nb"
    python -m jupyter nbconvert --to notebook --execute --inplace "$nb"
done

echo "submission: outputs/${STUDENT_ID}_final.csv"
