"""In-process scoring of one parses file under several resolver settings.

Shared by the executor search, the encoder ablation and the paper tables.
Every arm runs the extended tree's resolver on features built in this
process by the tree's own ``get_all_features`` (the same function
``build_features.py`` calls), and predicts with ``predicted_index`` (the
``torch.topk`` tie-break of the evaluator, ``grounding.resolution.cli``). A
row without a program, or whose execution raises, is a miss, so accuracies
use the parses file's full denominator (on test: the official 7,485 rows).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from grounding.paths import REPO_ROOT
from grounding.resolution import engine
from grounding.resolution.evaluate import split_flags
from grounding.resolution.ranking import predicted_index
from grounding.representation.features import get_all_colors
from grounding.resolution.stage2 import _EXEC_ERRORS, row_key

__all__ = ["load_all_rows", "strata", "keys_of", "evaluate_arms", "accuracy_summary",
           "STRATA", "split_of_parses", "concept_names", "as_array", "default_score",
           "scene_rows", "correct_under"]

STRATA = ("overall", "easy", "hard", "view_dependent", "view_independent")


def load_all_rows(parses) -> list[dict]:
    """Every row of a parses file, with or without a program."""
    path = Path(parses)
    path = path if path.is_absolute() else REPO_ROOT / path
    if not path.exists():
        sys.exit(f"no parses at {parses}")
    return [json.loads(line) for line in open(path) if line.strip()]


def split_of_parses(parses) -> str:
    """test or dev, from where the parses file lives (the strata table differs)."""
    parts = Path(parses).parts
    return "dev" if "dev" in parts else "test"


def keys_of(rows) -> list[int]:
    return [int(row_key(r)) for r in rows]


def strata(rows, split: str) -> dict[int, tuple[bool, bool]]:
    """row key -> (is_hard, is_view_dependent) from the split's strata table."""
    return {int(row_key(r)): tuple(split_flags(row_key(r), split=split)) for r in rows}


def scene_rows(rows, programs_of: Callable, *, representation="extended",
               stats: Counter | None = None, progress_every: int = 50,
               features: Callable | None = None):
    """Yield ``(row, concepts, valid, obj_ids)`` scene by scene.

    ``programs_of(row)`` lists every program that will run on the row, so the
    scene's features cover all of them. Rows whose scene is missing are
    counted in ``stats["scene_missing"]`` and not yielded. ``features(tree,
    scan_id, names, scenes)`` replaces the tree's own feature builder (the
    encoder ablation swaps single encoders this way).
    """
    stats = stats if stats is not None else Counter()
    tree = engine.tree(representation=representation)
    by_scan: dict[str, list] = {}
    for row in rows:
        by_scan.setdefault(row["scan_id"], []).append(row)
    scenes = engine.Scenes(representation=representation)
    for n, (scan_id, group) in enumerate(sorted(by_scan.items()), 1):
        try:
            scene = scenes.load(scan_id)
        except (FileNotFoundError, KeyError):
            stats["scene_missing"] += len(group)
            continue
        programs = [p for row in group for p in programs_of(row) if p]
        names = sorted(concept_names(tree, programs))
        concepts = (features(tree, scan_id, names, scenes) if features
                    else tree.get_all_features(scan_id, names, scenes, "gt"))
        valid = torch.arange(len(scene["pred_locs"])).to(tree.device)
        ids = [int(i) for i in scene["obj_ids"]]
        for row in group:
            yield row, concepts, valid, ids
        scenes.drop(scan_id)
        if progress_every and n % progress_every == 0:
            print(f"  [{n}/{len(by_scan)}] scans", flush=True)


def correct_under(score: Callable, program, concepts, valid, ids, target_id,
                  stats: Counter | None = None, label: str = "") -> bool:
    """Whether ``score`` picks the target (top-k tie-break); errors are misses."""
    if not program or int(target_id) not in ids:
        return False
    try:
        vec = score(program, concepts, valid)
    except _EXEC_ERRORS:
        if stats is not None:
            stats[f"execution_error{':' + label if label else ''}"] += 1
        return False
    return ids[predicted_index(vec)] == int(target_id)


def evaluate_arms(rows, arms: dict[str, Callable], *, representation="extended",
                  program_of: Callable | None = None, stats: Counter | None = None,
                  progress_every: int = 50,
                  features: Callable | None = None) -> dict[str, dict[int, bool]]:
    """{arm: {row key: correct}} for every row.

    ``arms`` maps a name to ``score(program, concepts, valid) -> vector``;
    ``program_of(arm, row)`` may rewrite a row's program per arm (default: the
    row's ``json_obj``). Features are built once per scene for the union of
    every arm's programs.
    """
    stats = stats if stats is not None else Counter()
    program_of = program_of or (lambda arm, row: row.get("json_obj"))
    out = {arm: {} for arm in arms}
    runnable = []
    for row in rows:
        if row.get("json_obj"):
            runnable.append(row)
        else:
            stats["no_program"] += 1
        for arm in arms:   # a miss unless scored below
            out[arm][int(row_key(row))] = False
    for row, concepts, valid, ids in scene_rows(
            runnable, lambda r: [program_of(a, r) for a in arms],
            representation=representation, stats=stats, progress_every=progress_every,
            features=features):
        key = int(row_key(row))
        for arm, score in arms.items():
            out[arm][key] = correct_under(score, program_of(arm, row), concepts, valid,
                                          ids, row["target_id"], stats, arm)
    return out


def accuracy_summary(correct: dict[int, bool], flags: dict[int, tuple[bool, bool]]) -> dict:
    """Accuracy overall and per stratum, in percent, with counts."""
    out = {}
    for name in STRATA:
        if name == "overall":
            keys = list(correct)
        else:
            want_hard = {"easy": False, "hard": True}.get(name)
            want_vd = {"view_dependent": True, "view_independent": False}.get(name)
            keys = [k for k in correct
                    if (want_hard is None or flags.get(k, (False, False))[0] == want_hard)
                    and (want_vd is None or flags.get(k, (False, False))[1] == want_vd)]
        c = sum(correct[k] for k in keys)
        out[name] = {"correct": int(c), "total": len(keys),
                     "accuracy_pp": round(100 * c / len(keys), 2) if keys else None}
    return out


def concept_names(tree, programs) -> set[str]:
    """Every feature key a list of programs needs: categories, relations, colours."""
    wanted: set[str] = set()
    for program in programs:
        wanted |= set(tree.get_all_relations(program))
        wanted |= set(tree.get_all_categories(program))
        wanted |= {f"color:{c}" for c in get_all_colors(program)}
    return wanted


def as_array(correct: dict[int, bool], keys: list[int]) -> np.ndarray:
    return np.array([bool(correct.get(k, False)) for k in keys], dtype=bool)


def default_score(config, representation="extended"):
    """Arm scorer: the tree's resolver under ``config``."""
    parse = engine.tree(config, representation).parse

    def score(program, concepts, valid):
        return parse("", program, concepts, valid)
    return score
