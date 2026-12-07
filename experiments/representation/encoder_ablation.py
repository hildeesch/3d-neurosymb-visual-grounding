#!/usr/bin/env python3
"""Scene-encoder interventions, one at a time, on dev.

The extended representation adds five interventions to LaSP's. Each can be on
or off independently:

    colour        colour evidence (off: every node's colour removed)
    isolation     the isolation encoder (off: ``isolated`` relations dropped,
                  as LaSP's table lacks it)
    wall          the new against-the-wall encoder (off: LaSP's own encoder)
    rank          ordinal ranks, rank 2+ (off: ranks ignored, as LaSP)
    label_map     heads and labels mapped to ScanNet's cleaned classes
                  (off: raw Nr3D labels)

Category scores are peak-normalised in every arm (the best-matching label
scores 1; no effect on predictions under the z-score executor). The CLIP logit
scale of the category term is an executor setting
(experiments/executor/mapping_search.py), at LaSP's 100 here unless the
--norm-overrides selection file records another.

``--mode add`` (default) starts from the BASELINE -- every intervention off --
and scores the baseline plus each intervention on its own, plus everything on
(``all``, for reference: whether the separate gains add up). Paired against
the baseline: delta = arm - baseline, positive = the intervention helps.
The final full-system numbers on test belong to the ablation
(experiments/ablation), not here.

``--mode remove`` is the reverse, for reference: the full system minus one
intervention at a time (delta = full - arm).

The baseline is the extended pipeline with every intervention reverted; it is
close to, but not the same code as, the ablation's ``lasp`` representation
(which runs LaSP's own encoders and predicate table).

Every arm runs the same parses and executor; arms are scored one after
another (a label-map change needs its own features) by the in-process runner
(top-k tie-break; a row without a program is a miss). Exact McNemar, bootstrap
CI, Holm over the arms.

    python -m experiments.parser_adaptation.checkpoint_parses --arm student
    python -m experiments.representation.encoder_ablation
    python -m experiments.representation.encoder_ablation --mode remove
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
from grounding.resolution.config import (CATEGORY_SCALE, DEFAULT_RESOLVER,
                                         load_category_scale, load_norm_overrides)
from grounding.resolution.stage2 import guard_split

OUT = RESULTS / "representation" / "encoder_ablation"
DEFAULT_DEV = "data/parses/dev/nr3d_dev_student_tree_v1_ext.jsonl"

INTERVENTIONS = ("colour", "isolation", "wall", "rank", "label_map")

LABELS = {
    "colour": "colour",
    "isolation": "isolation encoder",
    "wall": "wall encoder",
    "rank": "ordinal rank",
    "label_map": "ScanNet label map",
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


def rewrite(program, enabled: frozenset):
    if not program:
        return program
    if "colour" not in enabled:
        program = strip_colour(program)
    if "isolation" not in enabled:
        program = drop_relation(program, "isolated")
    return program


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


def category_kwargs(enabled: frozenset) -> dict:
    out = {}
    if "label_map" not in enabled:
        out["labels"] = "raw"
    return out


# --- arms --------------------------------------------------------------------------

def arms_for(mode: str, only=None) -> dict[str, frozenset]:
    """arm name -> the interventions it has on."""
    chosen = [i for i in INTERVENTIONS if not only or i in only]
    every = frozenset(INTERVENTIONS)
    if mode == "add":
        arms = {"baseline": frozenset()}
        arms.update({f"+{i}": frozenset({i}) for i in chosen})
        arms["all"] = every
    else:
        arms = {"full": every}
        arms.update({f"-{i}": every - {i} for i in chosen})
    return arms


def arm_label(arm: str) -> str:
    if arm == "baseline":
        return "baseline (all interventions off)"
    if arm == "all":
        return "all interventions on"
    if arm == "full":
        return "full system (all interventions on)"
    return ("+ " if arm[0] == "+" else "w/o ") + LABELS[arm[1:]]


def run_arm(enabled: frozenset, rows, config, stats):
    cfg = config if "rank" in enabled else config.updated(use_rank=False)
    score = R.default_score(cfg)
    features = None if "wall" in enabled else lasp_wall_features
    with category_setting(**category_kwargs(enabled)):
        return R.evaluate_arms(
            rows, {"arm": score},
            program_of=lambda _a, row: rewrite(row.get("json_obj"), enabled),
            features=features, stats=stats)["arm"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parses", default=DEFAULT_DEV)
    ap.add_argument("--mode", choices=["add", "remove"], default="add")
    ap.add_argument("--only", nargs="+", choices=list(INTERVENTIONS), default=None,
                    help="score only these interventions (plus the reference arms)")
    ap.add_argument("--confirm-on-test", action="store_true")
    ap.add_argument("--norm-overrides", default=None,
                    help="executor mapping for every arm (e.g. the dev selection)")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    guard_split(args.parses, args.confirm_on_test)

    arms = arms_for(args.mode, args.only)
    reference = "baseline" if args.mode == "add" else "full"
    rows = R.load_all_rows(args.parses)
    split = R.split_of_parses(args.parses)
    flags, keys = R.strata(rows, split), R.keys_of(rows)
    scale = load_category_scale(args.norm_overrides)
    config = DEFAULT_RESOLVER.updated(
        norm_overrides=load_norm_overrides(args.norm_overrides),
        category_scale=CATEGORY_SCALE if scale is None else scale)
    stats = Counter()
    correct = {}
    for arm, enabled in arms.items():
        t0 = time.time()
        print(f"\n=== {arm}: {arm_label(arm)} ===", flush=True)
        correct[arm] = run_arm(enabled, rows, config, stats)
        print(f"  {100 * sum(correct[arm].values()) / len(rows):.2f}%  "
              f"({time.time() - t0:.0f}s)")

    ref = R.as_array(correct[reference], keys)
    results = {}
    for arm, enabled in arms.items():
        entry = {"label": arm_label(arm), "enabled": sorted(enabled),
                 "accuracy": R.accuracy_summary(correct[arm], flags)}
        if arm != reference:
            y = R.as_array(correct[arm], keys)
            # add: arm - baseline; remove: full - arm. Positive = intervention helps
            entry["delta"] = (S.simple_contrast(y, ref, n_boot=args.n_boot, seed=args.seed)
                              if args.mode == "add" else
                              S.simple_contrast(ref, y, n_boot=args.n_boot, seed=args.seed))
        results[arm] = entry
    tested = [a for a in arms if a != reference]
    for arm, p in zip(tested, S.holm([results[a]["delta"]["p_exact"] for a in tested])):
        results[arm]["delta"]["p_holm"] = p

    report = {"producer": "experiments/representation/encoder_ablation.py",
              "git_commit": git_commit(), "command": " ".join(sys.argv),
              "mode": args.mode, "reference": reference,
              "parses": {"path": args.parses, "sha256": sha256(REPO_ROOT / args.parses)},
              "split": split, "n_rows": len(rows), "excluded": dict(stats),
              "executor": {"norm_mode": config.norm_mode,
                           "norm_overrides": dict(config.norm_overrides),
                           "category_scale": config.category_scale},
              "conventions": ("delta = arm - baseline" if args.mode == "add"
                              else "delta = full - arm")
                             + "; positive = the intervention helps; exact "
                               "sign-flip (McNemar) p, Holm over the arms",
              "arms": results}
    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{Path(args.parses).stem}{'' if args.mode == 'add' else '_remove'}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n{'arm':<14}{'acc':>8}{'Δ (pp)':>10}{'p (Holm)':>10}")
    for arm, e in results.items():
        c = e.get("delta")
        tail = f"{c['estimate_pp']:>+10.2f}{c['p_holm']:>10.2g}" if c else ""
        print(f"{arm:<14}{e['accuracy']['overall']['accuracy_pp']:>8.2f}{tail}")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
