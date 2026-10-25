"""Loading the provided dataset, the validation split, text building and submission writing.

Nothing in this module prints dataset content; callers report aggregates only.
"""

import csv
import json
import random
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


def write_submission(path: Path, query_ids: list[str], ranked_item_ids: list[list[str]], k: int = 10) -> None:
    """CSV in the Kaggle format: query_id,item_id_1,...,item_id_10, in the original query order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id"] + [f"item_id_{r}" for r in range(1, k + 1)])
        for qid, items in zip(query_ids, ranked_item_ids):
            assert len(items) == k and len(set(items)) == k, "each row needs k distinct item_ids"
            writer.writerow([qid] + list(items))
