#!/usr/bin/env python3
"""Scene-encoder interventions, one at a time: leave-one-out from the full system.

The extended representation adds several things to LaSP's. Each arm below
takes ONE of them back to LaSP (or out, where LaSP has none) and keeps
everything else of the full system -- parses, executor, the other encoders --
so its paired difference to ``full`` is that intervention's contribution in
context. The ablation's ``lasp`` representation level removes them all at once
(experiments/ablation); this splits that number up.

    full           the full system (extended representation)
    no_colour      no colour evidence (every node's colour removed)
    no_isolation   no isolation encoder (``isolated`` relations dropped, as
                   LaSP's table lacks it)
    lasp_wall      LaSP's own against-the-wall encoder in place of the thesis
                   wall encoder (annotated wall boxes)
    no_rank        ordinal ranks ignored (rank 2+, as LaSP)
    raw_labels     heads matched against raw Nr3D labels, not ScanNet's
                   cleaned classes (label map off)
    lasp_category  LaSP's category matching: raw labels, CLIP logit scale 100,
                   sum-normalised (instead of label map, scale 50, peak)

Arms are scored one after another (an arm that changes the category encoder
needs its own features), each by the in-process runner (top-k tie-break; a row
without a program is a miss). Paired against ``full``: exact McNemar,
bootstrap CI, Holm over the arms.

    python -m experiments.representation.encoder_ablation --confirm-on-test \\
        --parses data/parses/test/nr3d_test_student_tree_v1_ext.jsonl
    python -m experiments.representation.encoder_ablation \\
        --parses data/parses/dev/nr3d_dev_student_tree_v1_ext.jsonl --arms full no_colour
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from experiments.ablation import stats as S
from experiments.executor import runner as R
from grounding.paths import BASELINE_TREE, REPO_ROOT, RESULTS
from grounding.resolution.artifacts import git_commit, sha256
from grounding.resolution.config import DEFAULT_RESOLVER, load_norm_overrides
from grounding.resolution.stage2 import guard_split

OUT = RESULTS / "representation" / "encoder_ablation"
DEFAULT_TEST = "data/parses/test/nr3d_test_student_tree_v1_ext.jsonl"

ARMS = ("full", "no_colour", "no_isolation", "lasp_wall", "no_rank", "raw_labels",
        "lasp_category")

LABELS = {
    "full": "full system (extended representation)",
    "no_colour": "- colour",
    "no_isolation": "- isolation",
    "lasp_wall": "thesis wall encoder -> LaSP's",
    "no_rank": "- ordinal rank",
    "raw_labels": "- ScanNet label map (raw labels)",
    "lasp_category": "category matching -> LaSP's (raw, scale 100, sum)",
}


# --- program rewrites ----------------------------------------------------------

def strip_colour(program):
    out = copy.deepcopy(program)

    def walk(node):
        node.pop("color", None)
        for rel in node.get("relations") or []:
            for child in rel.get("objects") or []:
                walk(child)
    walk(out)
    return out


def drop_relation(program, name):
    out = copy.deepcopy(program)

    def walk(node):
        node["relations"] = [r for r in node.get("relations") or []
                             if r.get("relation_name") != name]
        for rel in node["relations"]:
            for child in rel.get("objects") or []:
                walk(child)
    walk(out)
    return out


PROGRAMS = {
    "no_colour": strip_colour,
    "no_isolation": lambda p: drop_relation(p, "isolated"),
}


# --- encoder swaps -----------------------------------------------------------------

def _lasp_wall_class():
    """LaSP's AgainstTheWall, from the baseline tree (no CLIP needed)."""
    if str(BASELINE_TREE) not in sys.path:
        sys.path.insert(0, str(BASELINE_TREE))
    from src.relation_encoders.unary import AgainstTheWall
    return AgainstTheWall


def lasp_wall_features(tree, scan_id, names, scenes):
    concepts = tree.get_all_features(scan_id, names, scenes, "gt")
    if "against wall" in concepts:
        scan = scenes.scans[scan_id]
        boxes = torch.from_numpy(np.vstack(scan["pred_locs"]))
        room = torch.from_numpy(scan["room_points"])
        concepts["against wall"] = _lasp_wall_class()(boxes, room).forward().float()
    return concepts


@contextmanager
def category_setting(*, labels=None, logit_scale=None, norm=None):
    """Switch the category matcher's module settings for one arm."""
    from grounding.representation import build, label_map
    saved = (label_map.LABEL_COLUMN, build.CATEGORY_LOGIT_SCALE, build.CATEGORY_NORM)
    try:
        if labels is not None:
            label_map.LABEL_COLUMN = labels
        if logit_scale is not None:
            build.CATEGORY_LOGIT_SCALE = logit_scale
        if norm is not None:
            build.CATEGORY_NORM = norm
        yield
    finally:
        label_map.LABEL_COLUMN, build.CATEGORY_LOGIT_SCALE, build.CATEGORY_NORM = saved


SETTINGS = {
    "raw_labels": dict(labels="raw"),
    "lasp_category": dict(labels="raw", logit_scale=100.0, norm="sum"),
}


# --- run --------------------------------------------------------------------------

def run_arm(arm, rows, config, stats):
    score = R.default_score(config.updated(use_rank=False) if arm == "no_rank" else config)
    rewrite = PROGRAMS.get(arm)
    program_of = (lambda _a, row: rewrite(row["json_obj"]) if row.get("json_obj")
                  else None) if rewrite else None
    features = lasp_wall_features if arm == "lasp_wall" else None
    with category_setting(**SETTINGS.get(arm, {})):
        return R.evaluate_arms(rows, {arm: score}, program_of=program_of,
                               features=features, stats=stats)[arm]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parses", default=DEFAULT_TEST)
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--confirm-on-test", action="store_true")
    ap.add_argument("--norm-overrides", default=None,
                    help="executor mapping for every arm (e.g. the dev selection)")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    guard_split(args.parses, args.confirm_on_test)
    arms = ["full", *[a for a in args.arms if a != "full"]]

    rows = R.load_all_rows(args.parses)
    split = R.split_of_parses(args.parses)
    flags, keys = R.strata(rows, split), R.keys_of(rows)
    config = DEFAULT_RESOLVER.updated(norm_overrides=load_norm_overrides(args.norm_overrides))
    stats = Counter()
    correct = {}
    for arm in arms:
        t0 = time.time()
        print(f"\n=== {arm}: {LABELS[arm]} ===", flush=True)
        correct[arm] = run_arm(arm, rows, config, stats)
        print(f"  {100 * sum(correct[arm].values()) / len(rows):.2f}%  "
              f"({time.time() - t0:.0f}s)")

    ref = R.as_array(correct["full"], keys)
    results = {}
    for arm in arms:
        entry = {"label": LABELS[arm],
                 "accuracy": R.accuracy_summary(correct[arm], flags)}
        if arm != "full":
            # full - arm: positive = what the intervention adds
            c = S.simple_contrast(ref, R.as_array(correct[arm], keys),
                                  n_boot=args.n_boot, seed=args.seed)
            entry["full_minus_arm"] = c
        results[arm] = entry
    ablated = [a for a in arms if a != "full"]
    for arm, p in zip(ablated, S.holm([results[a]["full_minus_arm"]["p_exact"]
                                       for a in ablated])):
        results[arm]["full_minus_arm"]["p_holm"] = p

    report = {"producer": "experiments/representation/encoder_ablation.py",
              "git_commit": git_commit(), "command": " ".join(sys.argv),
              "parses": {"path": args.parses, "sha256": sha256(REPO_ROOT / args.parses)},
              "split": split, "n_rows": len(rows), "excluded": dict(stats),
              "executor": {"norm_mode": config.norm_mode,
                           "norm_overrides": dict(config.norm_overrides)},
              "conventions": "full_minus_arm: positive = the intervention helps; "
                             "exact sign-flip (McNemar) p, Holm over the arms",
              "arms": results}
    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{Path(args.parses).stem}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n{'arm':<16}{'acc':>8}{'Δ full-arm':>12}{'p (Holm)':>10}")
    for arm, e in results.items():
        c = e.get("full_minus_arm")
        tail = f"{c['estimate_pp']:>+12.2f}{c['p_holm']:>10.2g}" if c else ""
        print(f"{arm:<16}{e['accuracy']['overall']['accuracy_pp']:>8.2f}{tail}")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
