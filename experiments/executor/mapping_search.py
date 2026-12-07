#!/usr/bin/env python3
"""Every sigmoid/softmax mapping of the relation scores, on dev; three confirmed on test.

The executor z-scores every relation over the scene's candidates and then maps
it with a sigmoid (independent, "penalise failure, no reward for excess") or a
softmax (exclusive, "more is always better"). This experiment tries every
assignment of the two maps to the relations, one choice per relation, so no
relation is hand-picked:

    search   on dev: every assignment over the K relations (2^K mappings) is
             scored exactly, and the best one is written to
             artifacts/results/executor/selection.json
    confirm  on test (--confirm-on-test): at each scale all-sigmoid,
             all-softmax and the best mapping of that scale on dev, plus the
             dev selection and LaSP's raw softmax for reference, paired
             against all-sigmoid at scale 100

Exact and cheap: a row's prediction depends only on the maps of the relations
its program uses (at any level, anchors included), so each row is executed
once per assignment of ITS relations (2^k_r runs, k_r is 1-3 for almost every
row), and the accuracy of every global assignment is the sum of the rows'
tables. Nothing is re-ranked from traces: each run is the full resolver with
``ResolverConfig.norm_overrides``.

Keys: ``--keys name`` (default) gives every relation name of the tree
vocabulary one choice (one name per encoder, 18 at most). ``--keys ranked``
also separates a relation with a rank in the program ("closest" = near rank 1,
"second from the left") as ``name|ranked``: the exclusive/threshold distinction
of the typed-calibration hypothesis.

CLIP logit scale: the category term's softmax temperature is an executor
setting too. ``--category-scales`` (default 100 50) repeats the enumeration
at each scale (100 = LaSP's, the scale the features are built at; another
scale re-scores the peak-normalised category scores exactly, see
``grounding.resolution.config.temper_category``), and the selection is over
every (scale, mapping) pair.

Selection: the highest dev accuracy; ties go to the scale listed first (100),
then to the mapping with the fewest softmax relations (closest to the shipped
all-sigmoid), then the lowest index.
Relations never seen on dev keep the sigmoid. Because the best of 2^K mappings
is optimistic on the rows that chose it, ``search`` also reports a
scene-grouped k-fold cross-validated accuracy of the selection procedure
(select on k-1 folds, score the held-out fold) -- the dev number to quote.

    python -m experiments.executor.mapping_search search \\
        --parses data/parses/dev/nr3d_dev_student_tree_v1_ext.jsonl
    python -m experiments.executor.mapping_search confirm --confirm-on-test \\
        --parses data/parses/test/nr3d_test_student_tree_v1_ext.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.ablation import stats as S
from experiments.executor import runner as R
from grounding.paths import REPO_ROOT, RESULTS
from grounding.parsing.fields import relations as program_relations
from grounding.representation.pipeline import ALL_VALID_RELATIONS
from grounding.resolution.artifacts import git_commit, sha256
from grounding.resolution.config import (BASELINE_RESOLVER, CATEGORY_SCALE,
                                         DEFAULT_RESOLVER, RANKED_SUFFIX)
from grounding.resolution.resolver import program_ranked
from grounding.resolution.stage2 import guard_split, row_key

OUT = RESULTS / "executor"
SELECTION = OUT / "selection.json"
#: The two maps compared, after z-scoring: bit 0 = sigmoid (shipped), 1 = softmax
SIGMOID, SOFTMAX = "zscore_sigmoid", "zscore"
#: Brute force over 2^K global mappings up to this K
MAX_KEYS = 24
#: A row with more distinct keys than this is scored under the two uniform
#: mappings only and counted (its table is filled by the nearest uniform one)
MAX_ROW_KEYS = 10

DEFAULT_DEV = "data/parses/dev/nr3d_dev_student_tree_v1_ext.jsonl"
#: CLIP logit scales of the category term tried by default: LaSP's 100, and 50
DEFAULT_SCALES = (CATEGORY_SCALE, 50.0)
DEFAULT_TEST = "data/parses/test/nr3d_test_student_tree_v1_ext.jsonl"


# --- keys -------------------------------------------------------------------

def row_keys(program, mode: str = "name") -> list[str]:
    """The override keys a program's relations use, sorted, every level."""
    keys = set()
    for rel in program_relations(program):
        name = rel.get("relation_name")
        if name not in ALL_VALID_RELATIONS:
            continue            # not executed, so its map cannot matter
        if mode == "ranked" and program_ranked(rel, DEFAULT_RESOLVER):
            keys.add(name + RANKED_SUFFIX)
        else:
            keys.add(name)
    return sorted(keys)


def config_for(assignment: dict[str, str], scale: float = CATEGORY_SCALE):
    """The shipped resolver with these relations mapped as given, at ``scale``."""
    overrides = {k: m for k, m in assignment.items() if m != SIGMOID}
    return DEFAULT_RESOLVER.updated(norm_mode=SIGMOID, norm_overrides=overrides,
                                    category_scale=scale)


def scale_key(scale: float) -> str:
    """A scale as a JSON key / arm suffix: 100.0 -> "100"."""
    return f"{float(scale):g}"


# --- dev tables ----------------------------------------------------------------

def row_tables(rows, mode: str, stats: Counter, scale: float = CATEGORY_SCALE):
    """Per row: (keys, table) with table[a] = correct under local assignment a.

    Bit i of ``a`` set = key i mapped by the softmax. Also returns the raw
    softmax (LaSP) reference per row.
    """
    tables, lasp = {}, {}
    lasp_score = R.default_score(DEFAULT_RESOLVER.updated(
        norm_mode=BASELINE_RESOLVER["norm_mode"]))
    scorers: dict = {}

    def scorer(assign_key):
        if assign_key not in scorers:
            scorers[assign_key] = R.default_score(config_for(dict(assign_key), scale))
        return scorers[assign_key]

    runnable = [r for r in rows if r.get("json_obj")]
    for row in rows:
        if not row.get("json_obj"):
            tables[int(row_key(row))] = ((), np.zeros(1, dtype=bool))
            lasp[int(row_key(row))] = False
    for row, concepts, valid, ids in R.scene_rows(runnable, lambda r: [r["json_obj"]],
                                                  stats=stats):
        key, program = int(row_key(row)), row["json_obj"]
        keys = row_keys(program, mode)
        lasp[key] = R.correct_under(lasp_score, program, concepts, valid, ids,
                                    row["target_id"], stats, "lasp_softmax")
        if len(keys) > MAX_ROW_KEYS:
            stats["rows_with_too_many_keys"] += 1
            uniform = {}
            for bit, m in ((0, SIGMOID), (1, SOFTMAX)):
                uniform[bit] = R.correct_under(
                    scorer(tuple((k, m) for k in keys)), program, concepts, valid, ids,
                    row["target_id"], stats)
            table = np.array([uniform[1 if bin(a).count("1") * 2 > len(keys) else 0]
                              for a in range(2 ** len(keys))], dtype=bool)
        else:
            table = np.zeros(2 ** len(keys), dtype=bool)
            for a in range(2 ** len(keys)):
                assign = tuple((k, SOFTMAX if a >> i & 1 else SIGMOID)
                               for i, k in enumerate(keys))
                table[a] = R.correct_under(scorer(assign), program, concepts, valid, ids,
                                           row["target_id"], stats)
        tables[key] = (tuple(keys), table)
    for row in runnable:                      # scene missing: a miss everywhere
        k = int(row_key(row))
        if k not in tables:
            tables[k] = ((), np.zeros(1, dtype=bool))
            lasp[k] = False
    return tables, lasp


def global_accuracy(tables: dict, keys_global: list[str], subset=None) -> np.ndarray:
    """Correct count of every global assignment g (bit i = keys_global[i] softmax)."""
    K = len(keys_global)
    if K > MAX_KEYS:
        raise SystemExit(f"{K} keys: 2^{K} mappings is too many to enumerate "
                         f"(limit {MAX_KEYS}); use --keys name")
    index = {k: i for i, k in enumerate(keys_global)}
    g = np.arange(2 ** K, dtype=np.int64)
    groups: dict[tuple, np.ndarray] = {}
    for key, (keys, table) in tables.items():
        if subset is not None and key not in subset:
            continue
        acc = groups.get(keys)
        groups[keys] = table.astype(np.int32) if acc is None else acc + table
    total = np.zeros(2 ** K, dtype=np.int64)
    for keys, table in groups.items():
        local = np.zeros(2 ** K, dtype=np.int64)
        for i, k in enumerate(keys):
            local |= ((g >> index[k]) & 1) << i
        total += table[local]
    return total


def best_assignment(acc: np.ndarray) -> tuple[int, int]:
    """(g, number of mappings tied at the max): fewest softmax, then lowest g."""
    top = acc.max()
    tied = np.flatnonzero(acc == top)
    pop = np.array([bin(int(t)).count("1") for t in tied])
    return int(tied[np.lexsort((tied, pop))[0]]), int(tied.size)


def decode(g: int, keys_global: list[str]) -> dict[str, str]:
    return {k: (SOFTMAX if g >> i & 1 else SIGMOID) for i, k in enumerate(keys_global)}


def folds_by_scene(rows, k: int, seed: int) -> dict[int, int]:
    """row key -> fold, every scene's rows in one fold (no scene leaks)."""
    def fold(scan):
        h = hashlib.sha256(f"{seed}:{scan}".encode()).digest()
        return int.from_bytes(h[:4], "little") % k
    return {int(row_key(r)): fold(r["scan_id"]) for r in rows}


def best_over_scales(accs: dict[float, np.ndarray]) -> tuple[float, int, int]:
    """(scale, g, mappings tied at the max over every scale).

    Ties go to the scale listed first, then fewest softmax, then lowest g.
    """
    top = max(int(a.max()) for a in accs.values())
    n_tied = sum(int((a == top).sum()) for a in accs.values())
    for scale, acc in accs.items():
        if int(acc.max()) == top:
            g, _ = best_assignment(acc)
            return scale, g, n_tied
    raise AssertionError("no scale reaches the maximum")


def cross_validate(tables_by_scale, keys_global, folds, k):
    """Held-out correct counts of the selection procedure and the uniform maps.

    The procedure picks the best (scale, mapping) on the other folds. The
    uniform maps are at the first scale (100), plus all-sigmoid at each scale.
    """
    all_ones = 2 ** len(keys_global) - 1
    first = next(iter(tables_by_scale))
    held = Counter()
    per_fold = []
    for f in range(k):
        train = {key for key, ff in folds.items() if ff != f}
        test = {key for key, ff in folds.items() if ff == f}
        scale, g, _ = best_over_scales(
            {s: global_accuracy(t, keys_global, train) for s, t in tables_by_scale.items()})
        acc_test = {s: global_accuracy(t, keys_global, test)
                    for s, t in tables_by_scale.items()}
        held["selected"] += int(acc_test[scale][g])
        held["all_sigmoid"] += int(acc_test[first][0])
        held["all_softmax"] += int(acc_test[first][all_ones])
        for s, a in acc_test.items():
            held[f"all_sigmoid@{scale_key(s)}"] += int(a[0])
        per_fold.append({"fold": f, "n": len(test), "category_scale": scale,
                         "selected_softmax": sorted(k_ for k_, m in
                                                    decode(g, keys_global).items()
                                                    if m == SOFTMAX)})
    return held, per_fold


# --- commands -------------------------------------------------------------------

def cmd_search(args) -> int:
    guard_split(args.parses, False)
    rows = R.load_all_rows(args.parses)
    n = len(rows)
    stats = Counter()
    t0 = time.time()
    scales = list(dict.fromkeys(float(x) for x in args.category_scales))
    tables_by_scale, lasp = {}, None
    for scale in scales:
        print(f"category logit scale {scale_key(scale)}: scoring every row's "
              "local mappings", flush=True)
        tables_by_scale[scale], lasp_s = row_tables(rows, args.keys, stats, scale)
        lasp = lasp if lasp is not None else lasp_s
    keys_global = sorted({k for t in tables_by_scale.values()
                          for keys, _ in t.values() for k in keys})
    first = scales[0]
    tables = tables_by_scale[first]
    use = Counter(k for keys, _ in tables.values() for k in keys)
    accs = {s: global_accuracy(t, keys_global) for s, t in tables_by_scale.items()}
    acc = accs[first]
    all_ones = 2 ** len(keys_global) - 1
    scale, g, n_tied = best_over_scales(accs)
    best = decode(g, keys_global)

    def pp(c):
        return round(100 * int(c) / n, 2)

    per_scale = {}
    for s_, a in accs.items():
        g_s, _ = best_assignment(a)
        per_scale[scale_key(s_)] = {
            "category_scale": s_,
            "all_sigmoid_pp": pp(a[0]), "all_softmax_pp": pp(a[all_ones]),
            "best_pp": pp(a[g_s]),
            "best_softmax": sorted(k for k, m in decode(g_s, keys_global).items()
                                   if m == SOFTMAX),
            "best_norm_overrides": {k: m for k, m in decode(g_s, keys_global).items()
                                    if m != SIGMOID}}

    marginal = []
    for i, k in enumerate(keys_global):
        marginal.append({
            "key": k, "rows": use[k],
            "softmax_alone_vs_all_sigmoid_pp": round(pp(acc[1 << i]) - pp(acc[0]), 2),
            "sigmoid_alone_vs_all_softmax_pp": round(pp(acc[all_ones & ~(1 << i)])
                                                    - pp(acc[all_ones]), 2),
            "selected": best[k]})
    order = np.argsort(-acc, kind="stable")[:args.top]
    folds = folds_by_scene(rows, args.folds, args.seed)
    held, per_fold = cross_validate(tables_by_scale, keys_global, folds, args.folds)
    lasp_correct = sum(lasp.values())

    report = {
        "producer": "experiments/executor/mapping_search.py search",
        "git_commit": git_commit(), "command": " ".join(sys.argv),
        "parses": {"path": args.parses, "sha256": sha256(REPO_ROOT / args.parses)},
        "n_rows": n, "keys_mode": args.keys, "maps": {"0": SIGMOID, "1": SOFTMAX},
        "keys": keys_global, "rows_per_key": dict(use),
        "n_mappings": int(acc.size), "excluded": dict(stats),
        "category_scales": scales,
        "dev": {
            "lasp_raw_softmax_pp": pp(lasp_correct),
            "all_sigmoid_pp": pp(acc[0]),
            "all_softmax_pp": pp(acc[all_ones]),
            "selected_pp": pp(accs[scale][g]),
            "selected_category_scale": scale,
            "n_tied_at_best": n_tied,
            "worst_pp": pp(acc.min()),
            "median_pp": round(float(np.median(acc)) * 100 / n, 2),
        },
        "cross_validation": {
            "folds": args.folds, "grouped_by": "scan_id", "seed": args.seed,
            "selected_pp": pp(held["selected"]),
            "all_sigmoid_pp": pp(held["all_sigmoid"]),
            "all_softmax_pp": pp(held["all_softmax"]),
            **{f"all_sigmoid@{scale_key(s_)}_pp": pp(held[f"all_sigmoid@{scale_key(s_)}"])
               for s_ in scales},
            "per_fold": per_fold,
            "note": "held-out accuracy of 'pick the best mapping on the other "
                    "folds'; quote this, not selected_pp, as the dev estimate",
        },
        "per_scale": per_scale,
        "selected": {"index": g, "category_scale": scale,
                     "softmax": sorted(k for k, m in best.items() if m == SOFTMAX),
                     "sigmoid": sorted(k for k, m in best.items() if m == SIGMOID)},
        "marginal": marginal,
        "top": [{"pp": pp(acc[i]), "softmax": sorted(k for k, m in
                                                     decode(int(i), keys_global).items()
                                                     if m == SOFTMAX)} for i in order],
        "seconds": round(time.time() - t0, 1),
    }
    out = Path(args.out)
    out = out if out.is_absolute() else REPO_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    (out / f"search_{Path(args.parses).stem}.json").write_text(json.dumps(report, indent=2) + "\n")
    selection = {
        "producer": report["producer"], "git_commit": report["git_commit"],
        "chosen_on": report["parses"], "keys_mode": args.keys,
        "norm_mode": SIGMOID,
        # Only the relations that differ from norm_mode; the evaluators read this
        "norm_overrides": {k: m for k, m in best.items() if m != SIGMOID},
        # CLIP logit scale of the category term; the evaluators read this too
        "category_scale": scale,
        "per_scale": {k: {"category_scale": v["category_scale"],
                          "norm_overrides": v["best_norm_overrides"],
                          "dev_pp": v["best_pp"]} for k, v in per_scale.items()},
        "dev_selected_pp": report["dev"]["selected_pp"],
        "dev_cv_pp": report["cross_validation"]["selected_pp"],
    }
    (out / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print_search(report)
    print(f"\nwrote {out / 'selection.json'} and search_{Path(args.parses).stem}.json")
    return 0


def print_search(r):
    d, cv = r["dev"], r["cross_validation"]
    print(f"\n{r['n_rows']} dev rows, {len(r['keys'])} keys -> {r['n_mappings']} mappings")
    print(f"  LaSP raw softmax   {d['lasp_raw_softmax_pp']:6.2f}")
    print(f"  all z-softmax      {d['all_softmax_pp']:6.2f}")
    print(f"  all z-sigmoid      {d['all_sigmoid_pp']:6.2f}   (shipped)")
    for key, ps in r.get("per_scale", {}).items():
        print(f"  CLIP scale {key:>5}: all-sigmoid {ps['all_sigmoid_pp']:6.2f}, "
              f"all-softmax {ps['all_softmax_pp']:6.2f}, best {ps['best_pp']:6.2f}")
    print(f"  selected           {d['selected_pp']:6.2f}   ({d['n_tied_at_best']} tied); "
          f"CLIP scale {scale_key(r['selected']['category_scale'])}, "
          f"softmax on: {', '.join(r['selected']['softmax']) or 'none'}")
    print(f"  {cv['folds']}-fold CV (scene-grouped): selected {cv['selected_pp']:.2f}, "
          f"all-sigmoid {cv['all_sigmoid_pp']:.2f}, all-softmax {cv['all_softmax_pp']:.2f}")
    print("\n  key                    rows   softmax alone   sigmoid alone   selected")
    for m in r["marginal"]:
        print(f"  {m['key']:<22}{m['rows']:>6}{m['softmax_alone_vs_all_sigmoid_pp']:>+15.2f}"
              f"{m['sigmoid_alone_vs_all_softmax_pp']:>+16.2f}   {m['selected']}")


def cmd_confirm(args) -> int:
    guard_split(args.parses, args.confirm_on_test)
    sel_path = Path(args.selection)
    sel_path = sel_path if sel_path.is_absolute() else REPO_ROOT / sel_path
    if not sel_path.exists():
        sys.exit(f"no {sel_path}; run `search` on dev first")
    selection = json.loads(sel_path.read_text())
    rows = R.load_all_rows(args.parses)
    split = R.split_of_parses(args.parses)
    flags = R.strata(rows, split)
    keys = R.keys_of(rows)
    configs = confirm_configs(selection)
    stats = Counter()
    correct = R.evaluate_arms(rows, {a: R.default_score(c) for a, c in configs.items()},
                              stats=stats)
    ref = R.as_array(correct["all_sigmoid"], keys)
    arms = {}
    for arm in configs:
        y = R.as_array(correct[arm], keys)
        entry = {"accuracy": R.accuracy_summary(correct[arm], flags)}
        if arm != "all_sigmoid":
            entry["vs_all_sigmoid"] = S.simple_contrast(y, ref, n_boot=args.n_boot,
                                                         seed=args.seed)
        arms[arm] = entry
    report = {
        "producer": "experiments/executor/mapping_search.py confirm",
        "git_commit": git_commit(), "command": " ".join(sys.argv),
        "parses": {"path": args.parses, "sha256": sha256(REPO_ROOT / args.parses)},
        "split": split, "n_rows": len(rows), "excluded": dict(stats),
        "selection": {"path": str(sel_path.relative_to(REPO_ROOT))
                      if sel_path.is_relative_to(REPO_ROOT) else str(sel_path),
                      "norm_overrides": selection["norm_overrides"],
                      "category_scale": selection.get("category_scale", CATEGORY_SCALE),
                      "chosen_on": selection.get("chosen_on")},
        "arm_settings": {a: {"norm_mode": c.norm_mode,
                             "norm_overrides": dict(c.norm_overrides),
                             "category_scale": c.category_scale}
                         for a, c in configs.items()},
        "arms": arms,
    }
    out = Path(args.out)
    out = out if out.is_absolute() else REPO_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"confirm_{Path(args.parses).stem}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n{'arm':<20}{'overall':>9}{'easy':>8}{'hard':>8}{'VD':>8}{'VI':>8}   vs all-sigmoid")
    for arm, e in arms.items():
        a = e["accuracy"]
        cells = "".join(f"{_pp(a[s]['accuracy_pp']):>8}" for s in R.STRATA[1:])
        vs = e.get("vs_all_sigmoid")
        tail = (f"   {vs['estimate_pp']:+.2f} pp, +{vs['wins']}/-{vs['losses']}, "
                f"p={vs['p_exact']:.3g}") if vs else ""
        print(f"{arm:<20}{_pp(a['overall']['accuracy_pp']):>9}{cells}{tail}")
    print(f"\nwrote {path}")
    return 0


def confirm_configs(selection: dict) -> dict:
    """Arms confirmed on test: LaSP's raw softmax, then per CLIP scale the
    uniform maps and that scale's best mapping on dev, then the selection.

    Arms at scale 100 keep their plain names (all_sigmoid, all_softmax, best);
    others carry the scale (all_sigmoid@50).
    """
    chosen = float(selection.get("category_scale", CATEGORY_SCALE))
    per_scale = selection.get("per_scale") or {
        scale_key(chosen): {"category_scale": chosen,
                            "norm_overrides": selection["norm_overrides"]}}
    configs = {"lasp_raw_softmax":
               DEFAULT_RESOLVER.updated(norm_mode=BASELINE_RESOLVER["norm_mode"])}
    for key, entry in per_scale.items():
        scale = float(entry["category_scale"])
        tag = "" if scale == CATEGORY_SCALE else f"@{scale_key(scale)}"
        configs[f"all_softmax{tag}"] = DEFAULT_RESOLVER.updated(
            norm_mode=SOFTMAX, category_scale=scale)
        configs[f"all_sigmoid{tag}"] = DEFAULT_RESOLVER.updated(
            norm_mode=SIGMOID, category_scale=scale)
        configs[f"best{tag}"] = DEFAULT_RESOLVER.updated(
            norm_mode=SIGMOID, norm_overrides=entry["norm_overrides"],
            category_scale=scale)
    configs["selected"] = DEFAULT_RESOLVER.updated(
        norm_mode=SIGMOID, norm_overrides=selection["norm_overrides"],
        category_scale=chosen)
    configs.setdefault("all_sigmoid", DEFAULT_RESOLVER.updated(norm_mode=SIGMOID))
    return configs


def _pp(v) -> str:
    return "-" if v is None else f"{v:.2f}"


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("search", help="every mapping on dev; writes selection.json")
    p.add_argument("--parses", default=DEFAULT_DEV)
    p.add_argument("--keys", choices=["name", "ranked"], default="name")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--category-scales", type=float, nargs="+", default=list(DEFAULT_SCALES),
                   help="CLIP logit scales of the category term to try (first = "
                        "preferred on ties; default: 100 50)")
    p.add_argument("--out", default=str(OUT.relative_to(REPO_ROOT)))
    p.set_defaults(run=cmd_search)
    p = sub.add_parser("confirm", help="the three mappings (+ LaSP) on test")
    p.add_argument("--parses", default=DEFAULT_TEST)
    p.add_argument("--selection", default=str(SELECTION.relative_to(REPO_ROOT)))
    p.add_argument("--confirm-on-test", action="store_true")
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(OUT.relative_to(REPO_ROOT)))
    p.set_defaults(run=cmd_confirm)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
