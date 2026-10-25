"""Shared helpers: seeding (required by the assignment) and the Recall@10 metric."""

import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

METRICS_DIR = Path(__file__).resolve().parent.parent / "outputs" / "metrics"


def set_seed(seed: int = 42) -> None:
    """Fix all random seeds, as required by the assignment's reproducibility rules."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def recall_at_k(predictions: dict[str, list[str]], gold: dict[str, str], k: int = 10) -> float:
    """Fraction of queries whose gold item_id is among the first k predicted item_ids.

    predictions: query_id -> ranked list of item_ids
    gold:        query_id -> correct item_id
    """
    hits = sum(gold[q] in predictions.get(q, [])[:k] for q in gold)
    return hits / len(gold)


def save_metrics(run: str, metrics: dict, config: dict) -> Path:
    """Numbers-only summary of a run (no data), readable without opening notebook outputs."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    path = METRICS_DIR / f"{run}.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump({"run": run, "time": datetime.now().isoformat(timespec="seconds"),
                   "metrics": metrics, "config": config}, f, indent=2)
    return path
