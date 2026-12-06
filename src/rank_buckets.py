"""Where the correct product sits in a saved ranking (held-out queries). Prints and saves aggregates only.

    python -m src.rank_buckets [RUN]      (seconds; writes outputs/metrics/rank-buckets-<RUN>.json)

Default RUN is the stage 2 ranking that the final stage 3 was built on. Buckets: ranks 1-10, 11-30 (re-scored by
stage 3), 31-50 (re-scored only in the top-50 ablation), 51-100, and not among the 100 candidates.
"""

import json
import sys
from pathlib import Path

from src.utils import save_metrics

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = "s3-modernbert-msmarco-top30-lce-stage1"
BUCKETS = (("1-10", 10), ("11-30", 30), ("31-50", 50), ("51-100", 100))


def main(run: str) -> None:
    pred = json.loads((ROOT / "outputs" / "predictions" / f"{run}_val.json").read_text(encoding="utf-8"))
    gold, preds = pred["gold"], pred["preds"]
    counts = {name: 0 for name, _ in BUCKETS} | {"not retrieved": 0}
    for qid, item in gold.items():
        ranked = preds[qid]
        if item not in ranked:
            counts["not retrieved"] += 1
            continue
        rank = ranked.index(item) + 1
        counts[next(name for name, top in BUCKETS if rank <= top)] += 1
    n = len(gold)
    shares = {k: round(v / n, 4) for k, v in counts.items()}
    print(f"{run}: {n} queries", shares)
    save_metrics(f"rank-buckets-{run}", shares, {"run": run, "split": f"held-out ({n} queries)"})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RUN)
