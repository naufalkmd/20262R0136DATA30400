"""How much the dataset's construction is worth, measured without using it. Prints and saves aggregates only.

    python -m src.construction_analysis      (seconds; writes outputs/metrics/construction-analysis.json)

Every training query has its own product, so a product that answers a training query is (almost) never the answer
to another query. For each stage's held-out predictions this reports Recall@1/@10 as ranked and with those products
removed after ranking (the 18,000 non-held-out training answers), and their share of the top-10 slots. For the final
test submission it reports the share of top-10 slots and of rank-1 predictions held by training answers (all
20,000), and how often two test queries share their rank-1 product. A diagnostic for the report: no pipeline step
uses it.
"""

import csv
from collections import Counter
from pathlib import Path

from src.data import load_predictions, load_train
from src.structure_check import linked_products
from src.utils import save_metrics

ROOT = Path(__file__).resolve().parents[1]
STAGES = {"bm25": "bm25", "stage1": "dense-e5basev1-ft-r2-p3", "stage2": "s3-modernbert-msmarco-top30-lce-stage1",
          "stage3_alone": "s3-modernbert-msmarco-top30-lce-alone", "final": "s3-modernbert-msmarco-top30-lce"}
SUBMISSION = ROOT / "outputs" / "submissions" / "s3-modernbert-msmarco-top30-lce" / "2024320084_final.csv"


def held_out(linked: set[str]) -> dict:
    out = {}
    for name, run in STAGES.items():
        p = load_predictions(ROOT / "outputs" / "predictions" / f"{run}_val.json")
        preds, gold = p["preds"], p["gold"]
        n = len(gold)
        kept = {q: [i for i in preds[q] if i not in linked] for q in gold}
        out[name] = {"recall@1": sum(preds[q][:1] == [g] for q, g in gold.items()) / n,
                     "recall@10": sum(g in preds[q][:10] for q, g in gold.items()) / n,
                     "recall@1_without_linked": sum(kept[q][:1] == [g] for q, g in gold.items()) / n,
                     "recall@10_without_linked": sum(g in kept[q][:10] for q, g in gold.items()) / n,
                     "linked_share_top10": sum(i in linked for q in gold for i in preds[q][:10]) / (10 * n),
                     "gold_linked": sum(g in linked for g in gold.values())}
    return out


def test_submission(train_items: set[str]) -> dict:
    with SUBMISSION.open(newline="", encoding="utf-8") as f:
        rows = [r[1:11] for r in list(csv.reader(f))[1:]]
    n = len(rows)
    top1 = Counter(r[0] for r in rows)
    return {"queries": n, "training_products": len(train_items),
            "linked_share_top10": sum(i in train_items for r in rows for i in r) / (10 * n),
            "linked_share_top1": sum(r[0] in train_items for r in rows) / n,
            "distinct_top1": len(top1), "queries_sharing_top1": sum(v for v in top1.values() if v > 1) / n,
            "min_wrong_top1": n - len(top1)}


def main() -> None:
    metrics = {"held_out": held_out(linked_products()),
               "test": test_submission({q["item_id"] for q in load_train()})}
    save_metrics("construction-analysis", metrics, {"stages": STAGES, "submission": SUBMISSION.name})
    for name, m in metrics["held_out"].items():
        print(f"{name:13s} R@10 {m['recall@10']:.4f} -> {m['recall@10_without_linked']:.4f} without linked | "
              f"R@1 {m['recall@1']:.4f} -> {m['recall@1_without_linked']:.4f} | linked share {m['linked_share_top10']:.3f}")
    t = metrics["test"]
    print(f"test: linked share of top-10 {t['linked_share_top10']:.3f}, of rank 1 {t['linked_share_top1']:.3f}; "
          f"{t['distinct_top1']} distinct rank-1 products, {t['queries_sharing_top1']:.3f} of queries share theirs")


if __name__ == "__main__":
    main()
