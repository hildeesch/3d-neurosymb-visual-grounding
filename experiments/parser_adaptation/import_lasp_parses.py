#!/usr/bin/env python3
"""Import LaSP's released GPT-4o parses as the ``lasp_gpt4o`` parser arm.

LaSP (Mi et al., EMNLP 2025) publishes the programs GPT-4o wrote for the Nr3D
test set in ``data/symbolic_exp/nr3d.jsonl`` of its repository; the baseline
tree (baselines/lasp) reads that file by default. Running those programs with
LaSP's encoders and executor is LaSP without the VLM step, exactly; running
them in our pipeline isolates our parser.

This writes them in the parses format every tool here reads
(``row_idx``, ``scan_id``, ``target_id``, ``sentence``, ``json_obj``) to
``data/parses/test/nr3d_test_lasp_gpt4o.jsonl``, with a ``.meta.json``. Each
program is kept as LaSP wrote it (no lowering). Every row is checked against
the test corpus: by its index when the file gives one and scene and target
agree, otherwise by scene, target and utterance. Rows that match nothing are
reported and left out; test expressions LaSP has no program for count as
misses in every evaluation (official denominator 7,485).

    python -m experiments.parser_adaptation.import_lasp_parses
    python -m experiments.parser_adaptation.import_lasp_parses --source /path/to/nr3d.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

from grounding.paths import CORPORA, RAW, REPO_ROOT
from grounding.resolution.artifacts import sha256

SOURCE = RAW / "symbolic_exp" / "nr3d.jsonl"
OUT = Path("data/parses/test/nr3d_test_lasp_gpt4o.jsonl")
CORPUS = CORPORA / "nr3d_test.csv"
#: LaSP's parser: GPT-4o (paper, Section 4.1)
MODEL = "gpt-4o-2024-08-06"


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def load_corpus(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return [{"row_idx": i, "scan_id": r["scan_id"], "target_id": int(r["target_id"]),
                 "utterance": r["utterance"]} for i, r in enumerate(csv.DictReader(fh))]


def program_of(row: dict):
    prog = row.get("json_obj", row.get("program"))
    if isinstance(prog, str):
        try:
            prog = json.loads(prog)
        except json.JSONDecodeError:
            return None
    return prog if isinstance(prog, dict) else None


def match(rows: list[dict], corpus: list[dict]) -> tuple[list[dict], Counter]:
    """Each LaSP row -> its test corpus row (or reported as unmatched)."""
    by_text = {}
    for c in corpus:
        by_text.setdefault((c["scan_id"], c["target_id"], _norm(c["utterance"])), c)
    stats, out, seen = Counter(), [], set()
    for r in rows:
        c = None
        idx = r.get("dataset_idx", r.get("row_idx"))
        if idx is not None and 0 <= int(idx) < len(corpus):
            cand = corpus[int(idx)]
            if cand["scan_id"] == r.get("scan_id") and \
                    cand["target_id"] == int(r.get("target_id", -1)):
                c, how = cand, "by_index"
        if c is None:
            text = r.get("utterance", r.get("sentence", r.get("text", "")))
            c = by_text.get((r.get("scan_id"), int(r.get("target_id", -1)), _norm(text)))
            how = "by_text"
        if c is None:
            stats["unmatched"] += 1
            continue
        if c["row_idx"] in seen:
            stats["duplicate"] += 1
            continue
        seen.add(c["row_idx"])
        stats[how] += 1
        prog = program_of(r)
        stats["no_program" if prog is None else "with_program"] += 1
        out.append({"row_idx": c["row_idx"], "scan_id": c["scan_id"],
                    "target_id": c["target_id"], "sentence": c["utterance"],
                    "json_obj": prog, "source": "lasp_gpt4o"})
    # One row per test expression, like our own parses files, so every
    # parser arm covers the same rows; an expression LaSP released no program
    # for counts as a failure (no program)
    stats["test_rows_without_lasp_parse"] = len(corpus) - len(seen)
    for c in corpus:
        if c["row_idx"] not in seen:
            out.append({"row_idx": c["row_idx"], "scan_id": c["scan_id"],
                        "target_id": c["target_id"], "sentence": c["utterance"],
                        "json_obj": None, "source": "lasp_gpt4o:missing"})
    return sorted(out, key=lambda r: r["row_idx"]), stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=SOURCE,
                    help="LaSP's data/symbolic_exp/nr3d.jsonl")
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    src = args.source if args.source.is_absolute() else REPO_ROOT / args.source
    if not src.exists():
        sys.exit(f"no LaSP parses at {src}; download data/symbolic_exp/nr3d.jsonl "
                 "from LaSP's repository (Sage-PhysicalAI/LaSP) and pass --source")
    rows = [json.loads(line) for line in open(src) if line.strip()]
    corpus = load_corpus(args.corpus if args.corpus.is_absolute() else REPO_ROOT / args.corpus)
    out_rows, stats = match(rows, corpus)
    if stats["unmatched"] > 0.01 * len(rows):
        sys.exit(f"{stats['unmatched']} of {len(rows)} LaSP rows match no test expression; "
                 f"is --source the Nr3D test file? ({dict(stats)})")
    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {"producer": "experiments/parser_adaptation/import_lasp_parses.py",
            "source": {"path": str(src), "sha256": sha256(src), "rows": len(rows)},
            "model": MODEL, "backend": "openai", "style": "lasp", "prompt": "lasp",
            "teacher": "lasp", "rows": len(out_rows), "matching": dict(stats),
            "note": "LaSP's released GPT-4o programs, unmodified (no lowering)"}
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out} ({len(out_rows)} rows): {dict(stats)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
