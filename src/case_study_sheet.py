"""Case studies for the report: the two held-out cases of Section 7.

    python -m src.case_study_sheet

Writes two files:
 - outputs/metrics/case-studies.json: numbers only (ranks, title-word counts, which reviews contain the words that
   separate the correct product from the first choice). The report's case-study numbers come from here.
 - outputs/case_studies/case_studies.md: the reviews and product texts, for the user to read. It contains dataset
   text, so it stays under outputs/ (never committed) and is not printed (project data-privacy rule).
Prints only IDs and numbers.
"""
import re
import sys
import traceback
from pathlib import Path

from src.data import CATALOG_FIELDS, load_catalog, load_predictions, load_train, split_train_val
from src.utils import save_metrics

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "outputs" / "predictions"
OUT = ROOT / "outputs" / "case_studies" / "case_studies.md"
FINAL = "s3-modernbert-msmarco-top30-lce"
STAGE2 = FINAL + "-stage1"  # the stage 2 ranker under stage 3 (trained on the out-of-fold queries only)
# (query, run whose first choice is compared with the correct product, what the case shows)
CASES = [("TR10900", STAGE2, "success: an identifying detail in a later review"),
         ("TR10358", FINAL, "failure: a near-identical variant")]
RET = "dense-e5basev1-ft-r2-p3"
# rank of the correct product after each step, for the report's case-study table (TR07922: BCE vs LCE stage 3)
TRACE = {"retriever": RET, "minilm_l6_alone": "rerank-minilm-pointwise-" + RET,
         "minilm_l12_alone": "rerank-minilm12-pointwise-q260-" + RET, "stage2": STAGE2,
         "long_context_alone": FINAL + "-alone", "final": FINAL,
         "bce_final": "s3-modernbert-msmarco-top30"}
TRACE_QUERIES = ["TR10900", "TR10358", "TR07922"]
STOP = set("a an the and or of for with to in on by at from as is are be this that it its x".split())


def title_words(text: str | None) -> set[str]:
    """Lower-cased alphanumeric words of two or more characters, without a few function words."""
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in STOP and len(w) > 1}


def product_block(label: str, item: dict) -> list[str]:
    lines = [f"### {label}: {item['item_id']}"]
    lines += [f"- **{f}**: {item[f]}" for f in CATALOG_FIELDS if item.get(f)]
    return lines + [""]


def main() -> None:
    catalog = {it["item_id"]: it for it in load_catalog()}
    _, val = split_train_val(load_train())
    queries = {q["query_id"]: q for q in val}
    runs = {r: load_predictions(PRED / f"{r}_val.json") for r in {STAGE2, FINAL}}
    lines = ["# Case studies (held-out queries) - contains dataset text, do not share or commit", ""]
    metrics = {}
    for qid, run, shows in CASES:
        q, gold = queries[qid], runs[run]["gold"][qid]
        first = runs[run]["preds"][qid][0]
        rank = {r: runs[r]["preds"][qid].index(gold) + 1 if gold in runs[r]["preds"][qid] else None for r in runs}
        g, t = catalog[gold], catalog[first]
        gw, tw = title_words(g.get("title")), title_words(t.get("title"))
        rev = [title_words(r.get("text")) for r in q["reviews"]]
        m = {"compared_with": "stage 2 first choice" if run == STAGE2 else "final first choice",
             "rank_stage2": rank[STAGE2], "rank_final": rank[FINAL],
             "same_store": g.get("store") == t.get("store"),
             "title_words_correct": len(gw), "title_words_first": len(tw), "title_words_shared": len(gw & tw),
             "words_only_correct": len(gw - tw), "words_only_first": len(tw - gw),
             "words_only_correct_per_review": [len(r & (gw - tw)) for r in rev],
             "words_only_first_per_review": [len(r & (tw - gw)) for r in rev],
             "review_word_counts": [len((r.get("text") or "").split()) for r in q["reviews"]]}
        metrics[qid] = m
        print(f"{qid}: {m}")
        lines += [f"## {qid} ({shows})", "",
                  f"Correct product rank: stage 2 {rank[STAGE2]}, final pipeline {rank[FINAL]}.", "", "### Reviews"]
        lines += [f"{n}. {r.get('text', '')}" for n, r in enumerate(q["reviews"], 1)] + [""]
        lines += product_block("Correct product", g)
        lines += product_block(f"First choice of {'stage 2' if run == STAGE2 else 'the final pipeline'}", t)
    trace_runs = {k: load_predictions(PRED / f"{r}_val.json") for k, r in TRACE.items()}
    for qid in TRACE_QUERIES:
        ranks = {}
        for k, d in trace_runs.items():
            p, g = d["preds"][qid], d["gold"][qid]
            ranks[k] = p.index(g) + 1 if g in p else None
        metrics.setdefault(qid, {})["rank_trace"] = ranks
        print(f"{qid} rank trace: {ranks}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    save_metrics("case-studies", metrics, {"final": FINAL, "stage2": STAGE2,
                 "title_words": "lower-cased alphanumeric words, length >= 2, minus a few function words"})
    print(f"written {OUT.relative_to(ROOT)} and outputs/metrics/case-studies.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)[-1]
        print(f"error {type(e).__name__} at {Path(tb.filename).name}:{tb.lineno}")
        sys.exit(1)
