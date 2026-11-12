"""Check saved outputs for files broken by a sudden power loss, before a run is resumed.

A power cut can leave a file at its full size whose contents never reached the disk (zeros), or a file that no
longer loads. The run's resume logic sees such a file as finished and would use it, so check first:

    python -m src.integrity_check              # everything under outputs/ (checkpoints excluded), about 1-2 min
    python -m src.integrity_check --hours 6    # only files written in the last 6 hours

Run it while nothing is writing to outputs/. Delete what it reports (the whole model or cache folder), then resume:
the run rebuilds it. Prints only paths, counts and error types, never file contents. Exit code 1 if anything is broken.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

OUT = Path(__file__).resolve().parents[1] / "outputs"


def tensors(obj):
    """Every tensor or array inside a loaded .pt object (dicts, lists and tuples searched)."""
    if torch.is_tensor(obj) or isinstance(obj, np.ndarray):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from tensors(v)


def check_model(p):
    with safe_open(str(p), "pt") as f:
        keys = list(f.keys())
        zero = sum(bool((f.get_tensor(k) == 0).all()) for k in keys)
    if zero > 0.1 * len(keys):   # a trained model has almost none; a file lost in the write cache is mostly zeros
        return f"{zero} of {len(keys)} weight tensors are all zeros"


def check_pt(p):
    found = 0
    for t in tensors(torch.load(p, map_location="cpu", weights_only=False)):
        t = torch.as_tensor(t)
        if not (t.is_floating_point() and t.numel()):
            continue
        found += 1
        if not torch.isfinite(t).all():
            return "contains NaN or inf"
        if (t == 0).all():
            return f"an array of shape {tuple(t.shape)} is all zeros"
        if t.ndim == 2 and (rows := int((t.abs().sum(1) == 0).sum())) > 0.01 * t.shape[0]:
            return f"{rows} of {t.shape[0]} rows are all zeros"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, help="only files modified in the last N hours")
    ap.add_argument("--checkpoints", action="store_true", help="also check training checkpoints (slow)")
    a = ap.parse_args()
    since = time.time() - a.hours * 3600 if a.hours else 0

    groups = {
        "models": (sorted(OUT.glob("models/**/model.safetensors")), check_model),
        "caches": (sorted(p for d in ("embeddings", "rerank_scores", "oof", "stage1") for p in OUT.glob(f"{d}/**/*.pt")), check_pt),
        "json": (sorted(p for d in ("predictions", "metrics") for p in OUT.glob(f"{d}/**/*.json")),
                 lambda p: json.loads(p.read_text(encoding="utf-8")) and None),
    }
    problems = []
    for name, (paths, check) in groups.items():
        paths = [p for p in paths if p.stat().st_mtime >= since and (a.checkpoints or "checkpoint-" not in str(p))]
        for p in paths:
            try:
                why = check(p)
            except Exception as e:   # a file that does not load: report the error type only
                why = f"does not load ({type(e).__name__})"
            if why:
                problems.append(f"{p.relative_to(OUT)}: {why}")
        print(f"{name}: {len(paths)} files checked")
    print("\n".join(["BROKEN (delete the folder, then resume):"] + problems) if problems else "all files OK")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
