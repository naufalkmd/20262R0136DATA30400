"""Shared helpers: seeding (required by the assignment) and the Recall@10 metric."""

import random

import numpy as np
import torch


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
