"""Paired comparisons for the report's Tables 2 and 3, from held-out predictions (query IDs only).

For each pair of runs: Recall@10 and Recall@1 of both, the difference with a paired bootstrap 95% interval
(5,000 resamples, seed 0) and the exact McNemar p-value; for each run of Table 2 also the share of
training-answer products in the top ten (dataset-construction check).

    python -m src.paired_tests        writes outputs/metrics/paired_tests.json and prints a summary
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from src.structure_check import check, linked_products

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "outputs" / "predictions"
OUT = ROOT / "outputs" / "metrics" / "paired_tests.json"
R = "dense-e5basev1-ft-r2-p3"
CE = f"rerank-minilm-pointwise-{R}"
CE_ZS = f"{CE}-from-rerank-minilm-pointwise-dense-e5basev1"
S3 = "s3-modernbert-msmarco-top30-lce"  # final stage 3 (LCE loss)
S3_BCE = "s3-modernbert-msmarco-top30"  # the first stage 3 (binary cross-entropy)

# (label, run, previous run) - Table 2, one component per row
CUMULATIVE = [("bm25", "bm25", None), ("zero-shot", "dense-e5basev1", "bm25"),
              ("round 1", "dense-e5basev1-ft", "dense-e5basev1"), ("round 2", R, "dense-e5basev1-ft"),
              ("cross-encoder weighted sum", f"{CE}-fused-bm25", R),
              ("learning to rank, tuning queries", "exp-ltr-v1-dev", f"{CE}-fused-bm25"),
              ("out-of-fold queries", "final-ltr", "exp-ltr-v1-dev"),
              ("long-context (final)", S3, f"{S3}-stage1")]
# (label, without, with) - Table 3
ABLATIONS = [("three epochs vs one", "dense-e5basev1-ft", "dense-e5basev1-ft-p3"),
             ("round-2 vs pretrained-model negatives", "dense-e5basev1-ft-p3", R),
             ("cross-encoder negatives, alone", CE_ZS, CE),
             ("cross-encoder negatives, weighted sum", f"{CE_ZS}-fused-bm25", f"{CE}-fused-bm25"),
             ("extra ranking features", "exp-ltr-v1-dev-base", "exp-ltr-v1-dev"),
             ("second cross-encoder", "exp-ltr-v1-dev-noce2", "exp-ltr-v1-dev"),
             ("out-of-fold queries", "exp-ltr-v1-dev", "final-ltr"),
             ("long-context stage", f"{S3}-stage1", S3),
             ("long-context model alone", f"{S3}-stage1", f"{S3}-alone"),
             ("LCE vs binary cross-entropy (stage 3)", S3_BCE, S3),
             ("LCE vs binary cross-entropy (stage-3 model alone)", f"{S3_BCE}-alone", f"{S3}-alone"),
             ("top 50 vs top 30 (BCE model)", S3_BCE, f"{S3_BCE}-score50"),
             ("top 50 vs top 30 (LCE model)", S3, f"{S3}-score50")]


def hits(run: str, k: int) -> np.ndarray:
    d = json.loads((PRED / f"{run}_val.json").read_text(encoding="utf-8"))
    return np.array([d["gold"][q] in d["preds"][q][:k] for q in sorted(d["gold"])])


def compare(without: str, with_: str, k: int) -> dict:
    x, y = hits(without, k), hits(with_, k)
    d = y.astype(int) - x
    rng = np.random.default_rng(0)
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    gained, lost = int((y & ~x).sum()), int((x & ~y).sum())
    return {"without": float(x.mean()), "with": float(y.mean()), "diff": float(d.mean()),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "gained": gained, "lost": lost,
            "mcnemar_p": float(binomtest(gained, gained + lost).pvalue) if gained + lost else 1.0}


def main() -> None:
    linked = linked_products()
    out = {"cumulative": [], "ablations": []}
    for label, run, prev in CUMULATIVE:
        row = {"label": label, "run": run, "recall@10": float(hits(run, 10).mean()), "recall@1": float(hits(run, 1).mean()),
               "linked_share_top10": check(PRED / f"{run}_val.json", linked)["linked_share_top10"]}
        if prev:
            row["vs_previous"] = {"previous": prev, "recall@10": compare(prev, run, 10), "recall@1": compare(prev, run, 1)}
        out["cumulative"].append(row)
    for label, a, b in ABLATIONS:
        out["ablations"].append({"label": label, "without": a, "with": b, "recall@10": compare(a, b, 10),
                                 "recall@1": compare(a, b, 1)})
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for r in out["cumulative"]:
        c = r.get("vs_previous", {}).get("recall@10")
        extra = f"  {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] p={c['mcnemar_p']:.2g}" if c else ""
        print(f"{r['label']:34s} R@10 {r['recall@10']:.4f} R@1 {r['recall@1']:.4f} share {100 * r['linked_share_top10']:.1f}%{extra}")
    for r in out["ablations"]:
        for k in ("recall@10", "recall@1"):
            c = r[k]
            print(f"{r['label']:40s} {k:9s} {c['without']:.4f} -> {c['with']:.4f} p={c['mcnemar_p']:.2g}")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
