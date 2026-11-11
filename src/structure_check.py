"""Is a validation gain the model's own? Recall@10 with and without products that answer another training query.

    python -m src.structure_check outputs/predictions/<run>_val.json [more runs ...]

Every training query has its own product, so a product that already answers another training query is (almost)
never the right answer. A model gain raises both Recall@10 numbers by about the same amount and leaves those
products' share of the top-10 slots near 41% (every run so far); a gain in the plain number only, or a falling share,
means part of the gain comes from how the dataset was built, not from the model. A diagnostic only: no pipeline
step uses it. Prints scores only.
"""

import sys
from pathlib import Path

from src.data import load_predictions, load_train, split_train_val


def linked_products() -> set[str]:
    """Products that answer one of the 18,000 non-validation training queries."""
    train_all, _ = split_train_val(load_train())
    return {q["item_id"] for q in train_all}


def check(path: Path, linked: set[str]) -> dict:
    p = load_predictions(path)
    preds, gold = p["preds"], p["gold"]
    n = len(gold)
    return {"recall@10": sum(gold[q] in preds[q][:10] for q in gold) / n,
            "recall@10_without_linked": sum(gold[q] in [i for i in preds[q] if i not in linked][:10] for q in gold) / n,
            "linked_share_top10": sum(i in linked for q in gold for i in preds[q][:10]) / (10 * n)}


def main() -> None:
    linked = linked_products()
    for arg in sys.argv[1:]:
        m = check(Path(arg), linked)
        print(f"{Path(arg).name}: R@10 {m['recall@10']:.4f} | without linked products {m['recall@10_without_linked']:.4f}"
              f" | linked share of top-10 {m['linked_share_top10']:.1%}")


if __name__ == "__main__":
    main()
