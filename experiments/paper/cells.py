"""One ablation cell (representation x executor) as an in-process, traceable scorer.

The ablation scores its cells in the trees' own evaluators. The failure
analysis and the timing need the same cells in this process, with the
resolver's trace available, so this builds them the same way:

* extended representation: the extended tree's resolver with the executor's
  normalisation (colour product and ordinal rank on, as the ablation passes);
* lasp representation: LaSP's encoders and predicate table with the resolver
  as the baseline tree's ``thesis_parse`` (rank off, no colour keys). For the
  LaSP executor that is ``softmax``, which reproduces LaSP's own ``parse``
  exactly (tests/test_executor_equivalence.py), so every cell is traceable.

``selected`` is the dev-chosen per-relation mapping
(artifacts/results/executor/selection.json); ``thesis`` is all z-sigmoid,
``lasp`` LaSP's softmax.
"""
from __future__ import annotations

from types import SimpleNamespace

from grounding.paths import REPO_ROOT
from grounding.representation.features import get_all_colors
from grounding.resolution import engine
from grounding.resolution.config import (BASELINE_RESOLVER, CATEGORY_SCALE,
                                         DEFAULT_RESOLVER, FROZEN_RESOLVER,
                                         load_category_scale, load_norm_overrides)

__all__ = ["REPRESENTATIONS", "EXECUTORS", "SELECTED_MAPPING", "norm_of",
           "overrides_of", "scale_of", "cell_tree", "wanted_concepts", "cell_tag"]

#: representation level -> execution tree
REPRESENTATIONS = {"extended": "extended", "lasp": "baseline"}
EXECUTORS = ("thesis", "lasp", "selected")
SELECTED_MAPPING = "artifacts/results/executor/selection.json"


def norm_of(executor: str) -> str:
    if executor not in EXECUTORS:
        raise ValueError(f"unknown executor {executor!r}; one of {EXECUTORS}")
    return BASELINE_RESOLVER["norm_mode"] if executor == "lasp" else FROZEN_RESOLVER["norm_mode"]


def overrides_of(executor: str, selection: str | None = None) -> tuple:
    if executor != "selected":
        return ()
    path = selection or str(REPO_ROOT / SELECTED_MAPPING)
    return load_norm_overrides(path)


def scale_of(executor: str, selection: str | None = None) -> float:
    """CLIP logit scale of the category term: the selection's, else 100."""
    if executor != "selected":
        return CATEGORY_SCALE
    scale = load_category_scale(selection or str(REPO_ROOT / SELECTED_MAPPING))
    return CATEGORY_SCALE if scale is None else scale


def cell_tree(representation: str, executor: str, selection: str | None = None):
    """A tree namespace whose ``parse`` is the traceable resolver of this cell."""
    tree_name = REPRESENTATIONS[representation]
    norm, overrides = norm_of(executor), overrides_of(executor, selection)
    scale = scale_of(executor, selection)
    if tree_name == "extended":
        config = DEFAULT_RESOLVER.updated(norm_mode=norm, norm_overrides=overrides,
                                          category_scale=scale)
        return engine.tree(config, "extended")
    base = engine.tree(representation="baseline")
    with engine.inside_tree("baseline"):
        from src.eval.eval_nr3d import thesis_parse
    scorer, _config = thesis_parse(norm, overrides, scale)
    return SimpleNamespace(**{**vars(base), "parse": scorer})


def wanted_concepts(tree, representation: str, programs) -> set[str]:
    """Feature keys the programs need; colour keys only where colour exists."""
    wanted: set[str] = set()
    for program in programs:
        wanted |= set(tree.get_all_relations(program))
        wanted |= set(tree.get_all_categories(program))
        if REPRESENTATIONS[representation] == "extended":
            wanted |= {f"color:{c}" for c in get_all_colors(program)}
    return wanted


def cell_tag(representation: str, executor: str) -> str:
    return f"{representation}__{executor}"
