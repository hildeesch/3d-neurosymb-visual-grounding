#!/usr/bin/env python3
"""Turn a dev checkpoint result into a parses file the dev experiments read.

``score_checkpoint.py --split dev`` stores every generation (``raw``) and the
model's tree (``program``) per row, but not ``target_id`` or ``json_obj``. The
dev experiments (executor mapping search, error analysis, encoder ablation)
read a parse_split-style jsonl, so this writes one: ``json_obj =
to_executable(tree)`` from the stored raw generation, exactly as
score_checkpoint scored it, and ``target_id`` from the frozen dev corpus.

    # the selected seed of a grid pair (default: the full system)
    python -m experiments.parser_adaptation.checkpoint_parses --arm student
    # any result file
    python -m experiments.parser_adaptation.checkpoint_parses \\
        --result artifacts/results/parser_adaptation/dev/grid_tree_v1/qwen3_from_qwen/random_size_matched_seed_2.json \\
        --out data/parses/dev/nr3d_dev_student_tree_v1_ext.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from experiments.parser_adaptation import teacher_student_grid as grid
from grounding.parsing.tree import parse_generation
from grounding.paths import CORPORA, REPO_ROOT

DEV_CORPUS = CORPORA / "nr3d_dev.jsonl"


def dev_parses_path(arm: str) -> str:
    return f"data/parses/dev/nr3d_dev_{arm}_{grid.PROMPT}_ext.jsonl"


def pair_of(arm: str) -> grid.Pair:
    for pair in grid.pairs():
        if pair.name == arm:
            return pair
    sys.exit(f"{arm!r} is not a trained grid arm "
             f"({', '.join(p.name for p in grid.pairs())})")


def selected_result(pair: grid.Pair) -> Path:
    run = grid.selected_run(pair)
    if not run:
        sys.exit(f"{pair.selection} does not exist; run the grid's select step")
    m = re.search(r"__seed(\d+)$", run)
    if not m:
        sys.exit(f"cannot read the seed from the selected run {run!r}")
    return REPO_ROOT / pair.dev_result(int(m.group(1)))


def convert(result: Path, out: Path, corpus: Path = DEV_CORPUS) -> dict:
    data = json.loads(result.read_text())
    if data.get("split") != "dev":
        sys.exit(f"{result} is split {data.get('split')!r}, not dev")
    targets = {}
    for line in open(corpus):
        if line.strip():
            r = json.loads(line)
            targets[int(r["row_idx"])] = int(r["target_id"])
    out.parent.mkdir(parents=True, exist_ok=True)
    n = n_ok = 0
    with open(out, "w") as fh:
        for row in sorted(data["rows"], key=lambda r: int(r["dataset_idx"])):
            key = int(row["dataset_idx"])
            _, json_obj, outcome = parse_generation(row.get("raw") or "")
            fh.write(json.dumps({
                "row_idx": key, "scan_id": row["scan_id"],
                "target_id": targets[key], "target_label": row.get("target_label"),
                "sentence": row.get("utterance"), "json_obj": json_obj,
                "raw": row.get("raw"), "program": row.get("program"),
                "outcome": outcome}, ensure_ascii=False) + "\n")
            n += 1
            n_ok += json_obj is not None
    meta = {"producer": "experiments/parser_adaptation/checkpoint_parses.py",
            "from_result": str(result.relative_to(REPO_ROOT))
            if result.is_relative_to(REPO_ROOT) else str(result),
            "model": data.get("model"), "adapter": data.get("adapter"),
            "prompt": data.get("prompt"), "grammar": data.get("grammar"),
            "style": "sft", "backend": "hf", "rows": n, "executable": n_ok}
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default=None,
                    help="grid arm whose selected dev result to convert "
                         "(student, student_coder, ...)")
    ap.add_argument("--result", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    if (args.arm is None) == (args.result is None):
        ap.error("pass --arm or --result")
    result = args.result if args.result else selected_result(pair_of(args.arm))
    result = result if result.is_absolute() else REPO_ROOT / result
    out = args.out or Path(dev_parses_path(args.arm or "custom"))
    out = out if out.is_absolute() else REPO_ROOT / out
    meta = convert(result, out)
    print(f"wrote {out} ({meta['executable']}/{meta['rows']} executable)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
