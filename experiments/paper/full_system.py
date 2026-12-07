#!/usr/bin/env python3
"""The full system against its baseline: ablation and interaction study.

Three components, each at its full or its baseline level:

    parser          full: the best distilled student on dev (the grid's dev
                    selection), unless --full-parser
                    baseline: LaSP's released GPT-4o programs (lasp_gpt4o, see
                    import_lasp_parses.py), unless --baseline-parser; with
                    lasp representation and executor that cell IS LaSP
                    without its VLM step
    representation  full: extended (all new scene encoders)   baseline: lasp
    executor        full: the dev selection (sigmoid/softmax mapping and CLIP
                    logit scale of the category term) if its cross-validated
                    dev accuracy beats all-sigmoid at scale 100, else
                    all-sigmoid at 100 (thesis), unless --full-executor
                    baseline: LaSP's softmax

That is a 2^3 design (8 cells, all on test). This script reads the cells the
ablation tool scored (experiments/ablation, same per-row dumps and test
rows) and reports

* the interaction study: every main effect and interaction of the 2^3
  design, exact sign-flip test, Holm over the interactions;
* the ablation study: the full system, the full system with ONE component at
  its baseline level, and the baseline (all three at baseline), each with
  accuracy, difference to the full system, the share of failures per cause
  (the failure table's causes, from experiments/error_analysis/categorise.py
  per cell), grounding time per query and tokens per query.

Time per query = the parser's mean parse time (its full timing run,
grounding_time --arm <parser>) + the cell's mean grounding time (features +
execution, grounding_time --grounding-only on the same seeded sample). Tokens
depend on the parser only (count_tokens). Every missing input is listed with
its command.

    python -m experiments.paper.full_system
    python -m experiments.paper.full_system --full-parser student_coder_from_qwen_coder
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from experiments.ablation import design as D
from experiments.ablation import stats as S
from experiments.efficiency.grounding_time import output_tag
from experiments.parser_adaptation import teacher_student_grid as grid
from grounding.paths import REPO_ROOT, RESULTS

OUT = RESULTS / "paper"
ABLATION = RESULTS / "ablation" / "test_tree_v1"
#: The ablation tool's record of scored cells (experiments/ablation/cli.py MANIFEST)
MANIFEST = "cells.json"
CAUSE_ORDER = ("no_program", "execution_error", "tie", "class", "conditions",
               "class_and_conditions", "unexplained")
COMPONENTS = ("parser", "representation", "executor")
#: The baseline parser: LaSP's own GPT-4o programs
BASELINE_PARSER = "lasp_gpt4o"
#: What LaSP reports for its parser (Mi et al., EMNLP 2025, Table 2: average
#: per expression, GPT-4o API + one RTX 4090, without the VLM step). We cannot
#: re-measure a parse we did not run, so the imported arm uses these.
LASP_REPORTED = {"tokens": 1200, "time_s": 2.1,
                 "source": "LaSP paper, Table 2 (GPT-4o API, RTX 4090)"}


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


# --- the full system's levels ---------------------------------------------

def dev_accuracy(pair) -> float | None:
    """Dev accuracy of a grid pair's selected seed (select_adapter's report)."""
    sel = _load(REPO_ROOT / pair.selection)
    if not sel:
        return None
    arm = next((a for a in sel.get("arms", []) if a.get("name") == sel.get("selected")), None)
    return None if arm is None else float(arm["accuracy"])


def best_student() -> tuple[str | None, dict]:
    """The grid arm with the highest dev accuracy, and every arm's."""
    accs = {pair.name: dev_accuracy(pair) for pair in grid.pairs()}
    known = {k: v for k, v in accs.items() if v is not None}
    if not known:
        return None, accs
    best = max(known, key=lambda k: (known[k], -list(accs).index(k)))
    return best, accs


def dev_parses(parser: str) -> str:
    """The dev parses checkpoint_parses writes for a grid arm."""
    return f"data/parses/dev/nr3d_dev_{parser}_{grid.PROMPT}_ext.jsonl"


def best_executor(parser: str) -> tuple[str, dict | None]:
    """selected if its CV dev accuracy beats all-sigmoid, else thesis.

    Reads the executor search run on ``parser``'s dev parses.
    """
    report = _load(RESULTS / "executor" / f"search_{Path(dev_parses(parser)).stem}.json")
    if not report:
        return "thesis", None
    cv = report["cross_validation"]
    choice = "selected" if cv["selected_pp"] > cv["all_sigmoid_pp"] else "thesis"
    return choice, {"cv_selected_pp": cv["selected_pp"], "cv_all_sigmoid_pp":
                    cv["all_sigmoid_pp"], "softmax": report["selected"]["softmax"],
                    "category_scale": report["selected"].get("category_scale", 100.0)}


def resolve(full_parser=None, baseline_parser=None, full_executor=None) -> dict:
    notes = {}
    if not full_parser:
        full_parser, accs = best_student()
        notes["dev_accuracy"] = accs
        if not full_parser:
            full_parser = D.FULL[0]
            notes["full_parser"] = (f"no grid pair has a dev selection yet; using "
                                    f"{full_parser} (pass --full-parser to choose)")
    if full_parser not in D.PARSER_ARMS:
        sys.exit(f"unknown parser arm {full_parser!r}")
    if not baseline_parser:
        baseline_parser = BASELINE_PARSER
    if baseline_parser not in D.PARSER_ARMS:
        sys.exit(f"unknown parser arm {baseline_parser!r}")
    if full_executor in (None, "auto"):
        full_executor, notes["executor_choice"] = best_executor(full_parser)
    return {"parser": (full_parser, baseline_parser),
            "representation": ("extended", "lasp"),
            "executor": (full_executor, "lasp"), "notes": notes}


def cell_of(levels: dict, swap=()) -> D.Cell:
    """The full cell with the components in ``swap`` at their baseline level."""
    return D.Cell(*(levels[f][1] if f in swap else levels[f][0] for f in COMPONENTS))


ROWS = (("full", ()), ("parser", ("parser",)), ("representation", ("representation",)),
        ("executor", ("executor",)), ("baseline", COMPONENTS))


# --- the study ---------------------------------------------------------------

def build(full_parser=None, baseline_parser=None, full_executor=None,
          n_boot=10_000, seed=0) -> tuple[dict, list[dict]]:
    """(study, missing inputs with their commands)."""
    levels = resolve(full_parser, baseline_parser, full_executor)
    fp, bp = levels["parser"]
    fe = levels["executor"][0]
    missing: list[dict] = []
    for p in (fp, bp):
        if p in D.EXTERNAL_PARSERS and not (REPO_ROOT / D.parses_for(p)).exists():
            missing.append({"key": f"parses:{p}", "path": D.parses_for(p),
                            "command": D.EXTERNAL_PARSERS[p]})
    manifest = _load(ABLATION / MANIFEST) or {"cells": {}}
    cells = [D.Cell(p, r, e) for p in levels["parser"] for r in levels["representation"]
             for e in levels["executor"]]
    absent = [c for c in cells if c.name not in manifest["cells"]]
    if absent:
        missing.append({"key": "full_system_cells",
                        "path": ", ".join(c.name for c in absent),
                        "command": f"python -m experiments.ablation run --parsers {fp} {bp} "
                                   f"--executors {fe} lasp"})
    y = {}
    if not absent:
        keys = manifest["population"]
        y = {c: S.load_correct(REPO_ROOT / manifest["cells"][c.name]["dump"], keys)
             for c in cells}

    study = {"levels": {f: {"full": levels[f][0], "baseline": levels[f][1]}
                        for f in COMPONENTS},
             "labels": {"parser": {"full": D.PARSER_ARMS[fp].label,
                                   "baseline": D.PARSER_ARMS[bp].label}},
             "notes": levels["notes"], "interactions": [], "ablation": []}
    kw = {"n_boot": n_boot, "seed": seed}

    if y:
        design = {f: levels[f][:2] for f in COMPONENTS}
        effects = S.factorial_effects(design, y, **kw)
        inter = [e for e in effects if e["order"] >= 2]
        for e, p in zip(inter, S.holm([e["p_exact"] for e in inter])):
            e["p_holm"] = p
        study["interactions"] = effects

    if y:
        study["configurations"] = configurations(levels, y, manifest, kw)

    full_cell = cell_of(levels)
    for name, swap in ROWS:
        cell = cell_of(levels, swap)
        row = {"row": name, "swapped": list(swap), "cell": cell.name,
               "parser": cell.parser, "representation": cell.representation,
               "executor": cell.executor}
        entry = manifest["cells"].get(cell.name)
        if entry:
            row["strata"] = {k: 100 * v["correct"] / v["total"]
                             for k, v in entry["scores"].items() if v.get("total")}
        if y:
            row["accuracy_pp"] = 100 * float(y[cell].mean())
            if cell != full_cell:
                c = S.simple_contrast(y[full_cell], y[cell], **kw)
                c["full_minus_row_pp"] = c.pop("estimate_pp")
                row["vs_full"] = c
        row.update(causes(cell, missing))
        row.update(cost(cell, missing))
        study["ablation"].append(row)
    return study, missing


#: The 2^3 configurations, from the baseline up: which interventions are on
COMBOS = ((), ("parser",), ("representation",), ("executor",),
          ("parser", "representation"), ("parser", "executor"),
          ("representation", "executor"), COMPONENTS)


def configurations(levels: dict, y: dict, manifest: dict, kw: dict) -> list[dict]:
    """Every configuration: accuracy, Δ vs the baseline, and its interaction.

    For a configuration with two or more interventions on, the interaction is
    its Δ minus the sum of the Δs of those interventions added alone, i.e. the
    per-expression contrast y_S - sum_{i in S} y_i + (|S| - 1) y_baseline;
    positive = they help more together than the sum of their separate gains.
    Exact sign-flip tests; Holm over the interaction rows.
    """
    base = cell_of(levels, COMPONENTS)
    rows = []
    for on in COMBOS:
        cell = cell_of(levels, tuple(f for f in COMPONENTS if f not in on))
        row = {"on": list(on), "cell": cell.name,
               "accuracy_pp": 100 * float(y[cell].mean())}
        entry = manifest["cells"].get(cell.name)
        if entry:
            row["strata"] = {k: 100 * v["correct"] / v["total"]
                             for k, v in entry["scores"].items() if v.get("total")}
        if on:
            c = S.simple_contrast(y[cell], y[base], **kw)
            row["vs_baseline"] = {"delta_pp": c["estimate_pp"], "p_exact": c["p_exact"],
                                  "wins": c["wins"], "losses": c["losses"]}
        if len(on) >= 2:
            weights = {cell: 1, base: len(on) - 1}
            for f in on:
                weights[cell_of(levels, tuple(g for g in COMPONENTS if g != f))] = -1
            c = S.contrast(y, weights, **kw)
            row["interaction"] = {"delta_pp": c["estimate_pp"], "p_exact": c["p_exact"]}
        rows.append(row)
    inter = [r for r in rows if "interaction" in r]
    for r, p in zip(inter, S.holm([r["interaction"]["p_exact"] for r in inter])):
        r["interaction"]["p_holm"] = p
    return rows


def causes(cell: D.Cell, missing: list) -> dict:
    """Share of failures per cause, from categorise's report for this cell."""
    stem = Path(D.parses_for(cell.parser)).stem
    name = stem if (cell.representation, cell.executor) == ("extended", "thesis") \
        else f"{stem}__{cell.representation}__{cell.executor}"
    path = RESULTS / "error_analysis" / name / "report.json"
    report = _load(path)
    if not report or "attribution" not in report:
        missing.append({"key": f"failures:{cell.name}", "path": _rel(path),
                        "command": "python -m experiments.error_analysis.categorise "
                                   f"--confirm-on-test --parses {D.parses_for(cell.parser)} "
                                   f"--representation {cell.representation} "
                                   f"--executor {cell.executor}"})
        return {}
    table = {r["cause"]: r for r in report["attribution"]["table"]}
    return {"n_failures": report["n_failures"],
            "causes_pct_of_failures": {c: table[c]["pct_of_failures"]
                                       for c in CAUSE_ORDER if c in table},
            "causes_n": {c: table[c]["n"] for c in CAUSE_ORDER if c in table}}


def cost(cell: D.Cell, missing: list) -> dict:
    """Mean tokens and time per query of one cell."""
    if cell.parser in D.EXTERNAL_PARSERS:
        return {"tokens": LASP_REPORTED["tokens"], "time_s": LASP_REPORTED["time_s"],
                "cost_reported": LASP_REPORTED["source"]}
    out = {}
    parses = Path(D.parses_for(cell.parser))
    tok_path = RESULTS / "efficiency" / "tokens" / f"{parses.stem}.json"
    tok = _load(tok_path)
    if tok:
        out["tokens"] = tok["per_query"]["total"]["mean"]
    else:
        missing.append({"key": f"tokens:{cell.parser}", "path": _rel(tok_path),
                        "command": f"python -m experiments.efficiency.count_tokens "
                                   f"--parses {parses}"})
    parse_path = RESULTS / "efficiency" / "time" / f"{cell.parser}.json"
    ground_path = (RESULTS / "efficiency" / "time" /
                   f"{output_tag(cell.parser, cell.representation, cell.executor, False, True)}.json")
    parse, ground = _load(parse_path), _load(ground_path)
    if not parse:
        missing.append({"key": f"time:{cell.parser}", "path": _rel(parse_path),
                        "command": f"python -m experiments.efficiency.grounding_time "
                                   f"--arm {cell.parser}"
                                   + ("  # llama-server serving this teacher"
                                      if D.PARSER_ARMS[cell.parser].student is None else "")})
    if not ground:
        missing.append({"key": f"grounding:{cell.name}", "path": _rel(ground_path),
                        "command": f"python -m experiments.efficiency.grounding_time "
                                   f"--arm {cell.parser} --representation "
                                   f"{cell.representation} --executor {cell.executor} "
                                   "--grounding-only"})
    if parse and ground:
        if parse["sample"]["seed"] != ground["sample"]["seed"] or \
                parse["sample"]["n"] != ground["sample"]["n"]:
            out["time_warning"] = "parse and grounding timed on different samples"
        out["parse_s"] = parse["summary"]["parse_s"]["mean"]
        out["grounding_s"] = ground["summary"]["grounding_s"]["mean"]
        out["time_s"] = out["parse_s"] + out["grounding_s"]
    return out


# --- output ----------------------------------------------------------------------

ROW_LABELS = {"full": "Full system", "parser": "w/o parser intervention",
              "representation": "w/o scene-encoder interventions",
              "executor": "w/o executor intervention", "baseline": "Baseline"}
#: Short column heads of the flipped ablation table
ROW_SHORT = {"full": "Full", "parser": "w/o P", "representation": "w/o R",
             "executor": "w/o E", "baseline": "Baseline"}
CAUSE_SHORT = {"no_program": "No prog.", "execution_error": "Exec. err.",
               "tie": "Tie", "class": "Class", "conditions": "Cond.",
               "class_and_conditions": "Class+cond.", "unexplained": "Unexpl."}


def cause_columns(study) -> list[str]:
    """Causes that occur in any row (zero everywhere: column dropped)."""
    seen = set()
    for r in study["ablation"]:
        seen |= {c for c, n in (r.get("causes_n") or {}).items() if n}
    return [c for c in CAUSE_ORDER if c in seen]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full-parser", default=None)
    ap.add_argument("--baseline-parser", default=None)
    ap.add_argument("--full-executor", choices=["auto", "thesis", "selected"],
                    default="auto")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    study, missing = build(args.full_parser, args.baseline_parser, args.full_executor,
                           args.n_boot, args.seed)
    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "full_system.json").write_text(json.dumps(
        {"study": study, "missing": missing}, indent=2) + "\n")
    lv = study["levels"]
    print(f"full system: parser {lv['parser']['full']}, representation extended, "
          f"executor {lv['executor']['full']}")
    print(f"baseline:    parser {lv['parser']['baseline']}, representation lasp, "
          f"executor lasp")
    for r in study["ablation"]:
        acc = r.get("accuracy_pp")
        print(f"  {ROW_LABELS[r['row']]:<34}"
              f"{'–' if acc is None else f'{acc:.2f}':>8}")
    if missing:
        print("\nmissing inputs:")
        for m in missing:
            print(f"  - {m['key']}: {m['path']}\n    {m['command']}")
    print(f"wrote {_rel(out / 'full_system.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
