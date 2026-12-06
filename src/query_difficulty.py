"""Recall@10 of the final run by query property (held-out queries). Prints and saves aggregates only.

    python -m src.query_difficulty      (seconds; writes outputs/metrics/query-difficulty.json)

Properties: total words of the five reviews (<= 200, > 800), and whether the correct product's store name appears
in the reviews (case-insensitive substring, as the ranking feature uses it).
"""

from pathlib import Path

from src.data import load_catalog, load_predictions, load_train, split_train_val
from src.utils import save_metrics

ROOT = Path(__file__).resolve().parents[1]
RUN = "s3-modernbert-msmarco-top30-lce"


def main() -> None:
    catalog = {it["item_id"]: it for it in load_catalog()}
    _, val = split_train_val(load_train())
    p = load_predictions(ROOT / "outputs" / "predictions" / f"{RUN}_val.json")
    groups: dict[str, list[bool]] = {}
    for q in val:
        hit = q["item_id"] in p["preds"][q["query_id"]][:10]
        text = " ".join(r.get("text") or "" for r in q["reviews"])
        words = len(text.split())
        store = (catalog[q["item_id"]].get("store") or "").strip().lower()
        for name, member in (("all", True), ("words<=200", words <= 200), ("words>800", words > 800),
                             ("store_in_reviews", bool(store) and store in text.lower()),
                             ("store_not_in_reviews", not (bool(store) and store in text.lower()))):
            if member:
                groups.setdefault(name, []).append(hit)
    n = len(val)
    metrics = {g: {"share": len(h) / n, "recall@10": sum(h) / len(h)} for g, h in groups.items()}
    save_metrics("query-difficulty", metrics, {"run": RUN, "split": "held-out (2000 queries)"})
    for g, m in metrics.items():
        print(f"{g:22s} share {m['share']:.3f}  R@10 {m['recall@10']:.3f}")


if __name__ == "__main__":
    main()
