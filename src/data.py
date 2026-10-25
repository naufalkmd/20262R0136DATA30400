"""Loading the provided dataset, the validation split, text building and submission writing.

Nothing in this module prints dataset content; callers report aggregates only.
"""

import csv
import json
import random
from datetime import datetime
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
CATALOG_FIELDS = ("title", "store", "features", "description")


def load_json(name: str, data_dir: Path = DATA_DIR) -> list[dict]:
    with (data_dir / name).open("r", encoding="utf-8") as f:
        return json.load(f)


def load_catalog(data_dir: Path = DATA_DIR) -> list[dict]:
    return load_json("catalog.json", data_dir)


def load_train(data_dir: Path = DATA_DIR) -> list[dict]:
    return load_json("train_gold.json", data_dir)


def load_test(data_dir: Path = DATA_DIR) -> list[dict]:
    return load_json("test_queries.json", data_dir)


def split_train_val(train: list[dict], n_val: int = 2000, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Fixed random hold-out of `n_val` training queries for local Recall@10."""
    idx = list(range(len(train)))
    random.Random(seed).shuffle(idx)
    val_idx = set(idx[:n_val])
    tr = [q for i, q in enumerate(train) if i not in val_idx]
    va = [q for i, q in enumerate(train) if i in val_idx]
    return tr, va


def product_text(item: dict, fields: tuple[str, ...] = CATALOG_FIELDS) -> str:
    """One text per product: the non-empty metadata fields joined with ' . '."""
    return " . ".join(item[f] for f in fields if item.get(f))


def query_text(query: dict) -> str:
    """One text per query: its five review texts joined."""
    return " ".join(r["text"] for r in query["reviews"] if r.get("text"))


def save_predictions(path: Path, preds: dict[str, list[str]], gold: dict[str, str], config: dict) -> None:
    """Validation run for later analysis: ranked item_ids per query, the gold item_id and the run's settings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump({"config": config, "gold": gold, "preds": preds}, f)


def load_predictions(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_submission(path: Path, query_ids: list[str], ranked_item_ids: list[list[str]], k: int = 10,
                     config: dict | None = None) -> Path:
    """CSV in the Kaggle format: query_id,item_id_1,...,item_id_10, in the original query order.

    `path` is the file to upload (overwritten on each run). A dated copy, plus the run's settings when given,
    is also kept in `<path's folder>/history/` so every version can be matched to its Kaggle score later.
    Returns the history copy's path.
    """
    for qid, items in zip(query_ids, ranked_item_ids):
        assert len(items) == k and len(set(items)) == k, f"{qid}: each row needs {k} distinct item_ids"
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    history = path.parent / "history" / f"{stamp}.csv"
    for out in (path, history):
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["query_id"] + [f"item_id_{r}" for r in range(1, k + 1)])
            writer.writerows([qid] + list(items) for qid, items in zip(query_ids, ranked_item_ids))
    if config is not None:
        with history.with_suffix(".json").open("w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
    return history
