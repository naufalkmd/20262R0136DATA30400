"""Trained models for the fast reproduction path (README, "Reproducing the final submission").

    python -m src.release pack               # after a full run.sh: zip what 05_final and 06 need -> upload the zip
    python -m src.release unpack <zip>       # run.sh does this when MODELS_ZIP is set
    python -m src.release compare <csv>      # a reproduced submission vs the one packed with the models
    python -m src.release kit                # inputs for stage-3 experiments on AWS -> unpack them there

The zip holds the fine-tuned E5 retriever, both fine-tuned cross-encoders, the long-context cross-encoder of stage
3, 04_crossfit's out-of-fold scores, the final submission they produced (as a reference) and a manifest with a SHA-256
per file. With it, run.sh runs only 05_final and 06_long_context (retrieval, scoring, LightGBM training and ranking)
instead of retraining every model.
Output: file names, counts and checksums only.
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
DEFAULT_ZIP = OUT / "release" / "data304_models.zip"
REFERENCE = OUT / "release" / "reference_final.csv"  # where unpack puts the packed submission
RETRIEVER = "dense-e5basev1-ft-r2-p3"  # 05_final's default RETRIEVER_RUN (the round-2 E5)
STAGE3 = "s3-modernbert-msmarco-top30-lce"  # 06_long_context's default RUN (the long-context cross-encoder, LCE loss)
MODELS = (RETRIEVER, f"rerank-minilm-pointwise-{RETRIEVER}", f"rerank-minilm12-pointwise-q260-{RETRIEVER}",
          STAGE3)  # retriever, CE, CE2, stage-3 CE
OOF_DIR = OUT / "oof" / RETRIEVER  # 04_crossfit's folds for that retriever
N_FOLDS = 5  # 04_crossfit's N_FOLDS
FINAL_RUN = STAGE3  # the run whose submission is final (06_long_context)
MANIFEST = "manifest.json"
REF_IN_ZIP = "reference/final_submission.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def default_submission() -> Path:
    return OUT / "submissions" / FINAL_RUN / f"{os.environ.get('STUDENT_ID', '2024320084')}_final.csv"


def pack(zip_path: Path, submission: Path, allow_partial: bool) -> None:
    missing = [m for m in MODELS if not (OUT / "models" / m / "final" / "model.safetensors").exists()]
    if missing:
        sys.exit(f"missing trained models {missing}: run the full run.sh first")
    folds = sorted(OOF_DIR.glob("fold*.pt"))
    if len(folds) != N_FOLDS and not allow_partial:
        sys.exit(f"{len(folds)} of {N_FOLDS} cross-fitted folds in {OOF_DIR.relative_to(ROOT).as_posix()}/: "
                 "run 04_crossfit for all folds, then 05_final")
    if not submission.exists():
        sys.exit(f"{submission} not found: run 05_final (STAGE1=1) and 06_long_context with SUBMIT=1")
    files = [p for m in MODELS for p in sorted((OUT / "models" / m / "final").rglob("*")) if p.is_file()] + folds
    if submission.stat().st_mtime < max(p.stat().st_mtime for p in files):
        sys.exit(f"{submission.relative_to(ROOT)} is older than the models or folds: run 05_final and 06_long_context "
                 "again so it matches them")

    entries = {p.relative_to(ROOT).as_posix(): p for p in files}
    entries[REF_IN_ZIP] = submission
    metrics_path = OUT / "metrics" / f"{FINAL_RUN}.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")).get("metrics", {}) if metrics_path.exists() else {}
    manifest = {"created": datetime.now().isoformat(timespec="seconds"), "folds": len(folds),
                "submission": submission.relative_to(ROOT).as_posix(), "metrics": metrics,
                "files": {name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for name, p in entries.items()}}
    _write_zip(zip_path, entries, manifest)
    print(f"packed {len(entries)} files ({len(folds)} of {N_FOLDS} folds) into {zip_path} "
          f"({zip_path.stat().st_size / 2**20:.0f} MB)\nSHA-256 {sha256(zip_path)}")


def _write_zip(zip_path: Path, entries: dict[str, Path], manifest: dict) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_path.with_name(zip_path.name + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.writestr(MANIFEST, json.dumps(manifest, indent=2))
        for name, p in entries.items():
            z.write(p, name)
    tmp.replace(zip_path)


def kit(zip_path: Path, stage1_run: str, stage3_runs: list[str]) -> None:
    """Inputs for stage-3 experiments on another machine (AWS): stage 2's saved scores and, for each stage-3 run, its
    trained model and cached scores. Same manifest as `pack`, so `unpack` extracts it and checks every file. Stage-3
    caches are stamped with the model's SHA-256, so they stay valid after the copy."""
    dirs = [OUT / "stage1" / stage1_run] + [d for r in stage3_runs
                                            for d in (OUT / "models" / r / "final", OUT / "rerank_scores" / r)]
    missing = [d.relative_to(ROOT).as_posix() for d in dirs if not d.is_dir()]
    if missing:
        sys.exit(f"missing {missing}: run 05_final (STAGE1=1) and 06_long_context first")
    entries = {p.relative_to(ROOT).as_posix(): p for d in dirs for p in sorted(d.rglob("*")) if p.is_file()}
    manifest = {"created": datetime.now().isoformat(timespec="seconds"), "folds": 0, "kit": True,
                "files": {name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for name, p in entries.items()}}
    _write_zip(zip_path, entries, manifest)
    print(f"packed {len(entries)} files into {zip_path} ({zip_path.stat().st_size / 2**20:.0f} MB)\n"
          f"SHA-256 {sha256(zip_path)}")


def unpack(zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path) as z:
        manifest = json.loads(z.read(MANIFEST))
        names = sorted(set(z.namelist()) - {MANIFEST})
        if set(names) != set(manifest["files"]):
            sys.exit("the zip and its manifest disagree: download the zip again")
        written = 0
        for name in names:
            if name == REF_IN_ZIP:
                target = REFERENCE
            elif name.startswith("outputs/") and ".." not in Path(name).parts:
                target = ROOT / name
            else:
                sys.exit(f"unexpected entry in the zip: {name}")
            want = manifest["files"][name]["sha256"]
            if target.exists() and target != REFERENCE:
                if sha256(target) == want:
                    continue  # already in place
                sys.exit(f"{target.relative_to(ROOT)} exists and differs from the zip's copy: move it away first")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            if sha256(target) != want:
                target.unlink()
                sys.exit(f"checksum mismatch for {name}: download the zip again")
            written += 1
    print(f"unpacked {written} of {len(names)} files ({manifest['folds']} cross-fitted folds; packed {manifest['created']})")


def compare(submission: Path, reference: Path) -> None:
    def read(path: Path) -> list[list[str]]:
        if not path.exists():
            sys.exit(f"{path} not found")
        with path.open(newline="", encoding="utf-8") as f:
            return list(csv.reader(f))

    a, b = read(submission), read(reference)
    if a[0] != b[0] or [r[0] for r in a[1:]] != [r[0] for r in b[1:]]:
        sys.exit("the two files differ in header or query order")
    a, b = a[1:], b[1:]
    same = sum(x[1:] == y[1:] for x, y in zip(a, b))
    top1 = sum(x[1] == y[1] for x, y in zip(a, b))
    overlap = sum(len(set(x[1:]) & set(y[1:])) for x, y in zip(a, b)) / (10 * len(a))
    print(f"reproduced vs packed submission ({len(a)} queries): identical top-10 lists {same / len(a):.1%}, "
          f"same top-1 {top1 / len(a):.1%}, top-10 overlap {overlap:.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack", help="zip the trained models, fold scores and final submission")
    p.add_argument("--out", type=Path, default=DEFAULT_ZIP)
    p.add_argument("--submission", type=Path, default=None,
                   help=f"default: outputs/submissions/{FINAL_RUN}/<STUDENT_ID>_final.csv")
    p.add_argument("--allow-partial-folds", action="store_true", help="pack even if 04_crossfit has not run every fold")
    u = sub.add_parser("unpack", help="extract a packed zip into outputs/ and check every file's checksum")
    u.add_argument("zip", type=Path)
    c = sub.add_parser("compare", help="compare a submission with the packed reference")
    c.add_argument("submission", type=Path)
    c.add_argument("--reference", type=Path, default=REFERENCE)
    k = sub.add_parser("kit", help="zip stage 2's scores and stage-3 models and caches for experiments on AWS")
    k.add_argument("--out", type=Path, default=OUT / "release" / "aws_inputs.zip")
    k.add_argument("--stage1-run", default="final-ltr", help="05_final run saved with STAGE1=1")
    k.add_argument("--stage3-run", action="append", default=None,
                   help=f"stage-3 model to include, with its cached scores (repeatable; default {STAGE3}; 'none' for none)")
    args = parser.parse_args()
    if args.cmd == "pack":
        pack(args.out, args.submission or default_submission(), args.allow_partial_folds)
    elif args.cmd == "unpack":
        unpack(args.zip)
    elif args.cmd == "kit":
        runs = [r for r in (args.stage3_run or [STAGE3]) if r != "none"]
        kit(args.out, args.stage1_run, runs)
    else:
        compare(args.submission, args.reference)


if __name__ == "__main__":
    main()
