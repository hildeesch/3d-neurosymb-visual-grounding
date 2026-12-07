#!/usr/bin/env python3
"""Collect every number of the Results section into tables (Markdown + LaTeX).

Reads the result files the experiments write and fills five tables; for every
input that is missing it prints the command that produces it, so

    python -m experiments.paper.results

is both the table builder and the to-do list. Nothing here scores anything.

    parser     accuracy (overall, easy, hard, view-dep., view-indep.) of the
               full system with each parser arm, the arm under LaSP's
               representation and executor, tokens per query and grounding
               time per query; GPT-4o is LaSP's own row (Mi et al., EMNLP 2025)
    encoders   on dev: the baseline with every encoder intervention off,
               each intervention added alone, and all on
    executor   LaSP softmax, all z-softmax, all z-sigmoid and the best
               per-relation mix: dev, dev cross-validated, test
    ablation   single-factor ablations of the full system and the factorial
               effects (main effects, interactions, Holm within family)
    failures   one cause per test failure of the full system

Writes artifacts/results/paper/{results.md, tables.tex, inputs.json}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.paper import full_system
from grounding.paths import REPO_ROOT, RESULTS

OUT = RESULTS / "paper"

#: Mi et al., "Language-to-Space Programming for Training-Free 3D Visual
#: Grounding", EMNLP 2025. Table 1, ground-truth labels (our setting: the
#: evaluators use --label_type gt); Table 2, average per-expression grounding
#: time and tokens on a random Nr3D subset, one RTX 4090 (subset size, and
#: whether tokens are input+output, not stated). "w/o VLM" is the configuration
#: that matches ours: one LLM call (semantic parsing) per expression.
LASP_GPT4O = {
    "label": "GPT-4o (LaSP, w/o VLM)", "model": "gpt-4o-2024-08-06",
    "source": "Mi et al., EMNLP 2025: Tab. 1 (GT labels), Tab. 2",
    "overall": 65.7, "easy": 75.6, "hard": 56.2, "view_dependent": 58.7,
    "view_independent": 69.1, "time_s": 2.1, "tokens": 1200,
}
LASP_GPT4O_VLM = {
    "label": "GPT-4o + VLM (LaSP, full)", "model": "gpt-4o-2024-08-06",
    "source": "Mi et al., EMNLP 2025: Tab. 1 (GT labels), Tab. 2",
    "overall": 67.8, "easy": 76.3, "hard": 59.6, "view_dependent": 61.6,
    "view_independent": 71.0, "time_s": 7.7, "tokens": 3100,
}

STRATA = ("overall", "easy", "hard", "view_dependent", "view_independent")
STRATA_HEAD = ("Overall", "Easy", "Hard", "View-dep.", "View-indep.")

#: Parser rows of the table, in order: the zero-shot teachers, then the grid
PARSER_ROWS = ("teacher_gpt4o", "teacher_qwen", "teacher_qwen_coder", "student",
               "student_coder", "student_from_qwen_coder",
               "student_coder_from_qwen_coder")


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


class Inputs:
    """Result files, with the command that makes each missing one."""

    def __init__(self):
        self.used, self.missing = {}, {}

    def get(self, key, path: Path, command: str):
        data = _load(path)
        if data is None:
            self.missing[key] = {"path": _rel(path), "command": command}
        else:
            self.used[key] = _rel(path)
        return data

    def stale(self, key, path: Path, command: str, reason: str):
        """A result file that exists but predates a change: rerun it."""
        self.used.pop(key, None)
        self.missing[key] = {"path": _rel(path), "command": command, "stale": reason}
        return None


#: GPT-4o with LaSP's prompt on the dev rows (experiments/parser_adaptation/lasp_gpt4o_dev.py)
LASP_DEV_PARSES = "data/parses/dev/nr3d_dev_lasp_gpt4o.jsonl"

#: Fixed cause numbers, shared by the failure table and the ablation table
CAUSE_NUMBER = {c: f"C{i}" for i, c in enumerate(
    ("no_program", "execution_error", "tie", "class", "conditions",
     "class_and_conditions", "unexplained"), 1)}


def best_marks(values, mode="max", digits=2) -> list[bool]:
    """Which entries to bold: the best displayed value (ties all bold)."""
    shown = [None if v is None else round(v, digits) for v in values]
    present = [v for v in shown if v is not None]
    if not present:
        return [False] * len(values)
    best = max(present) if mode == "max" else min(present)
    return [v is not None and v == best for v in shown]


def bold(text: str, on: bool, tex: bool = True) -> str:
    if not on or text in ("–", "--"):
        return text
    return rf"\textbf{{{text}}}" if tex else f"**{text}**"



def fmt(v, digits=2, signed=False) -> str:
    if v is None:
        return "–"
    return f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"


def p_fmt(p) -> str:
    if p is None:
        return "–"
    return f"{p:.2g}" if p >= 1e-3 else f"{p:.0e}"


# --- inputs ----------------------------------------------------------------------

def gather(args) -> tuple[dict, Inputs]:
    from experiments.ablation import design as D

    inp = Inputs()
    ab_dir = RESULTS / "ablation" / f"test_tree_v1{'_nogrammar' if args.no_grammar else ''}"
    executors = "thesis lasp" + (" selected" if args.executor == "selected" else "")
    ablation = inp.get("ablation", ab_dir / "ablation.json",
                       "python -m experiments.ablation run --parsers "
                       + " ".join(["lasp_gpt4o"] + [p for p in PARSER_ROWS
                                                    if p != "teacher_gpt4o" or args.own_gpt4o])
                       + f" --executors {executors}"
                       + (" --no-grammar" if args.no_grammar else ""))
    data = {"ablation": ablation, "tokens": {}, "time": {}}
    for arm in PARSER_ROWS:
        if arm == "teacher_gpt4o" and not args.own_gpt4o:
            continue
        parses = Path(D.parses_for(arm, not args.no_grammar))
        data["tokens"][arm] = inp.get(
            f"tokens:{arm}", RESULTS / "efficiency" / "tokens" / f"{parses.stem}.json",
            f"python -m experiments.efficiency.count_tokens --parses {parses}")
        tag = arm + ("_nogrammar" if args.no_grammar and arm != "teacher_gpt4o" else "")
        data["time"][arm] = inp.get(
            f"time:{arm}", RESULTS / "efficiency" / "time" / f"{tag}.json",
            f"python -m experiments.efficiency.grounding_time --arm {arm}"
            + (" --no-grammar" if args.no_grammar else "")
            + ("  # llama-server serving this teacher" if arm.startswith("teacher_q") else ""))
    # Everything below is about the full system's parser (chosen on dev)
    fp = args.full_parser
    full = Path(D.parses_for(fp, not args.no_grammar))
    dev = Path(f"data/parses/dev/nr3d_dev_{fp}_tree_v1_ext.jsonl")
    data["dev_parses"] = inp.get(
        "dev_parses", REPO_ROOT / (str(dev) + ".meta.json"),
        f"python -m experiments.parser_adaptation.checkpoint_parses --arm {fp}")
    search_path = RESULTS / "executor" / f"search_{dev.stem}.json"
    search_cmd = f"python -m experiments.executor.mapping_search search --parses {dev}"
    data["search"] = inp.get("executor_search", search_path, search_cmd)
    if data["search"] and "per_scale" not in data["search"]:
        data["search"] = inp.stale("executor_search", search_path, search_cmd,
                                   "made before the CLIP logit scale was an executor setting")
    confirm_path = RESULTS / "executor" / f"confirm_{full.stem}.json"
    confirm_cmd = (f"python -m experiments.executor.mapping_search confirm "
                   f"--confirm-on-test --parses {full}")
    data["confirm"] = inp.get("executor_confirm", confirm_path, confirm_cmd)
    if data["confirm"] and "best" not in data["confirm"].get("arms", {}):
        data["confirm"] = inp.stale("executor_confirm", confirm_path, confirm_cmd,
                                    "made before the CLIP logit scale was an executor setting")
    overrides = (" --norm-overrides artifacts/results/executor/selection.json"
                 if args.executor == "selected" else "")
    enc_path = RESULTS / "representation" / "encoder_ablation" / f"{dev.stem}.json"
    enc_cmd = f"python -m experiments.representation.encoder_ablation --parses {dev}{overrides}"
    data["encoders"] = inp.get("encoder_ablation", enc_path, enc_cmd)
    if data["encoders"] and "+category" in data["encoders"].get("arms", {}):
        data["encoders"] = inp.stale("encoder_ablation", enc_path, enc_cmd,
                                     "still has the category arm (now an executor setting); "
                                     "its 'all' arm includes CLIP scale 50")
    # Failure causes of the baseline (LaSP) on dev, before any intervention
    lasp_dev = Path(LASP_DEV_PARSES)
    data["failures_dev_baseline"] = inp.get(
        "failures_dev_baseline",
        RESULTS / "error_analysis" / f"{lasp_dev.stem}__lasp__lasp" / "report.json",
        f"python -m experiments.parser_adaptation.lasp_gpt4o_dev --prompt <LaSP's parsing "
        f"prompt>   # then:\n  python -m experiments.error_analysis.categorise "
        f"--parses {lasp_dev} --representation lasp --executor lasp")
    name = full.stem if args.executor == "thesis" else f"{full.stem}__extended__{args.executor}"
    data["failures"] = inp.get(
        "failures", RESULTS / "error_analysis" / name / "report.json",
        f"python -m experiments.error_analysis.categorise --confirm-on-test "
        f"--oracle-head --parses {full} --executor {args.executor}")
    return data, inp


# --- tables ------------------------------------------------------------------------

def cell(ablation, parser, rep, ex):
    if not ablation:
        return None
    return next((c for c in ablation["cells"] if c["parser"] == parser
                 and c["representation"] == rep and c["executor"] == ex), None)


def strata_pp(c) -> dict:
    out = {}
    for s in STRATA:
        v = (c or {}).get("strata", {}).get(s)
        out[s] = 100 * v["correct"] / v["total"] if v and v.get("total") else None
    if c and out["overall"] is None:
        out["overall"] = c.get("accuracy_pp")
    return out


def parser_table(data, args) -> list[dict]:
    from experiments.ablation import design as D
    rows = []
    for arm in PARSER_ROWS:
        if arm == "teacher_gpt4o" and not args.own_gpt4o:
            # LaSP's released GPT-4o programs, scored in our setting when the
            # ablation has them; otherwise LaSP's published row
            measured = cell(data["ablation"], "lasp_gpt4o", "extended", args.executor)
            if measured:
                lasp = cell(data["ablation"], "lasp_gpt4o", "lasp", "lasp")
                rows.append({"arm": "lasp_gpt4o", "label": "GPT-4o (LaSP's parses)",
                             "kind": "zero-shot", **strata_pp(measured),
                             "lasp_overall": strata_pp(lasp)["overall"] if lasp else None,
                             "tokens": LASP_GPT4O["tokens"], "tokens_in": None,
                             "tokens_out": None, "time_s": LASP_GPT4O["time_s"],
                             "parse_s": None, "source": "this work",
                             "cost_reported": LASP_GPT4O["source"]})
                continue
            rows.append({"arm": arm, "label": LASP_GPT4O["label"], "kind": "zero-shot",
                         **{s: LASP_GPT4O[s] for s in STRATA},
                         "lasp_overall": LASP_GPT4O["overall"],
                         "tokens": LASP_GPT4O["tokens"], "tokens_in": None,
                         "tokens_out": None, "time_s": LASP_GPT4O["time_s"],
                         "parse_s": None, "source": LASP_GPT4O["source"]})
            continue
        info = D.PARSER_ARMS[arm]
        full = cell(data["ablation"], arm, "extended", args.executor)
        lasp = cell(data["ablation"], arm, "lasp", "lasp")
        tok = (data["tokens"].get(arm) or {}).get("per_query", {})
        tim = (data["time"].get(arm) or {}).get("summary", {})
        rows.append({
            "arm": arm, "label": info.label,
            "kind": "zero-shot" if info.student is None else "distilled",
            **strata_pp(full), "lasp_overall": strata_pp(lasp)["overall"] if lasp else None,
            "tokens": (tok.get("total") or {}).get("mean"),
            "tokens_in": (tok.get("input") or {}).get("mean"),
            "tokens_out": (tok.get("output") or {}).get("mean"),
            "time_s": (tim.get("total_s") or {}).get("mean"),
            "parse_s": (tim.get("parse_s") or {}).get("mean"),
            "source": "this work"})
    return rows


def encoder_table(data, args) -> list[dict]:
    """Dev: the baseline (all interventions off), each added alone, all on."""
    rows = []
    enc = data.get("encoders")
    if enc:
        for arm, e in enc["arms"].items():
            c = e.get("delta") or {}
            rows.append({"arm": arm, "label": e["label"],
                         "accuracy": e["accuracy"]["overall"]["accuracy_pp"],
                         "delta": c.get("estimate_pp"), "ci": c.get("ci95_pp"),
                         "p": c.get("p_holm", c.get("p_exact"))})
    return rows


def executor_table(data) -> list[dict]:
    """LaSP's softmax, then per CLIP logit scale: all-softmax, all-sigmoid and
    that scale's best mapping on dev. ``selected`` marks the dev choice."""
    s, c = data.get("search"), data.get("confirm")
    per_scale = (s or {}).get("per_scale") or {"100": {"category_scale": 100.0}}
    chosen = (s or {}).get("selected", {})
    chosen_scale = chosen.get("category_scale")
    names = [("lasp_raw_softmax", "LaSP softmax (no z-score)", 100.0,
              (s or {}).get("dev", {}).get("lasp_raw_softmax_pp"))]
    for key, ps in per_scale.items():
        scale = float(ps["category_scale"])
        tag = "" if scale == 100.0 else f"@{key}"
        names += [(f"all_softmax{tag}", "z-score + softmax, all conditions", scale,
                   ps.get("all_softmax_pp")),
                  (f"all_sigmoid{tag}", "z-score + sigmoid, all conditions", scale,
                   ps.get("all_sigmoid_pp")),
                  (f"best{tag}", "z-score + best sigmoid/softmax mix (dev)", scale,
                   ps.get("best_pp"))]
    rows = []
    for arm, label, scale, dev in names:
        selected = (arm.startswith("best") and chosen_scale is not None
                    and float(chosen_scale) == scale)
        row = {"arm": arm, "label": label, "category_scale": scale, "dev": dev,
               "selected": selected,
               "softmax": per_scale.get(f"{scale:g}", {}).get("best_softmax")
               if arm.startswith("best") else None}
        if c and arm in c["arms"]:
            e = c["arms"][arm]
            row.update({f"test_{k}": e["accuracy"][k]["accuracy_pp"] for k in STRATA})
            vs = e.get("vs_all_sigmoid") or {}
            row.update(delta=vs.get("estimate_pp"), p=vs.get("p_exact"))
        rows.append(row)
    return rows


def ablation_rows(data) -> tuple[list[dict], list[dict]]:
    ab = data.get("ablation")
    if not ab:
        return [], []
    singles = [{"label": a["label"], "delta": a["delta_full_minus_ablated_pp"],
                "ci": a["ci95_pp"], "wins": a["wins"], "losses": a["losses"],
                "p": a["p_exact"]} for a in ab["ablations"]]
    effects = []
    for d in ab["factorial"]:
        for e in d["effects"]:
            effects.append({"family": d["family"], "design": d["design"],
                            "effect": e["effect"], "order": e["order"],
                            "estimate": e["estimate_pp"], "ci": e["ci95_pp"],
                            "p": e["p_exact"], "p_holm": e.get("p_holm")})
    return singles, effects


def failure_rows(data) -> tuple[list[dict], dict]:
    rep = data.get("failures")
    if not rep or "attribution" not in rep:
        return [], {}
    att = rep["attribution"]
    return att["table"], {"n_rows": rep["n_rows"], "accuracy": rep["accuracy"],
                          "n_failures": rep["n_failures"],
                          "terms_favouring_chosen": att.get("terms_favouring_chosen"),
                          "rebuild_mismatches": att.get("rebuild_mismatches"),
                          "oracle_head_check": att.get("oracle_head_check")}


def failure_rows_dev_baseline(data) -> tuple[list[dict], dict]:
    """Failure causes of LaSP (its GPT-4o parses, encoders, executor) on dev."""
    return failure_rows({"failures": data.get("failures_dev_baseline")})


# --- rendering ----------------------------------------------------------------------

def md_table(head, rows) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *["| " + " | ".join(r) + " |" for r in rows]]


def render_md(t, inp, args) -> str:
    L = [f"# Results tables (test, {args.executor} executor"
         f"{', no grammar' if args.no_grammar else ''})", ""]
    L += ["## Semantic parser", ""]
    L += md_table(["Parser", *STRATA_HEAD, "LaSP rep.+exec.", "Tokens/query (in+out)",
                   "Time/query (s)", "Source"],
                  [[r["label"], *[fmt(r[s], 1 if r["source"] != "this work" else 2)
                                  for s in STRATA],
                    fmt(r["lasp_overall"]),
                    ("–" if r["tokens"] is None else
                     f"{r['tokens']:.0f}" + (f" ({r['tokens_in']:.0f}+{r['tokens_out']:.0f})"
                                             if r["tokens_in"] is not None else "")),
                    ("–" if r["time_s"] is None else
                     f"{r['time_s']:.2f}" + (f" (parse {r['parse_s']:.2f})"
                                             if r["parse_s"] is not None else "")),
                    r["source"]] for r in t["parser"]])
    L += ["", "GPT-4o is LaSP's published row (GT labels, without the VLM step: one "
          "LLM call per expression, as here). It runs LaSP's prompt, representation "
          "and executor, so compare it with the 'LaSP rep.+exec.' column; its time "
          "and tokens were measured by LaSP on an RTX 4090 with the API, ours on "
          "this machine.", ""]
    L += ["## Scene encoders (dev: each intervention added to the baseline)", ""]
    enc = t["encoders"]
    marks = best_marks([r["accuracy"] for r in enc])
    L += md_table(["Arm", "Accuracy", "Δ vs baseline (pp)", "p (Holm)"],
                  [[r["label"], bold(fmt(r["accuracy"]), m, tex=False),
                    fmt(r["delta"], signed=True), p_fmt(r["p"])]
                   for r, m in zip(enc, marks)])
    L += ["", "## Executor calibration", ""]
    ex = t["executor"]
    cols = ["dev", *[f"test_{k}" for k in STRATA]]
    marks = {c: best_marks([r.get(c) for r in ex]) for c in cols}
    L += md_table(["Mapping", "CLIP scale", "Dev", *[f"Test {h}" for h in STRATA_HEAD],
                   "Δ vs all-sigmoid (100)", "p"],
                  [[r["label"] + (" ← selected" if r.get("selected") else ""),
                    f"{r['category_scale']:g}",
                    *[bold(fmt(r.get(c)), marks[c][i], tex=False) for c in cols],
                    fmt(r.get("delta"), signed=True), p_fmt(r.get("p"))]
                   for i, r in enumerate(ex)])
    for r in ex:
        if r["arm"].startswith("best") and r.get("softmax") is not None:
            L += ["", f"Best mix at CLIP scale {r['category_scale']:g} (dev): softmax on "
                  f"{', '.join(r['softmax']) or 'none'}; sigmoid on every other relation."]
    fs = t.get("full_system") or {}
    if fs.get("configurations"):
        L += ["", "## Full system: interactions (test)", "",
              "Every combination of the three interventions (P = parser, R = scene "
              "encoders, E = executor). Δ = row − baseline (pp). Interaction = Δ minus "
              "the sum of the Δs of its interventions added alone; p Holm-corrected "
              "over the interaction rows.", ""]
        L += md_table(["Configuration", *STRATA_HEAD, "Δ", "p", "Interaction", "p (Holm)"],
                      interaction_rows(fs, tex=False))
    if fs and fs.get("ablation"):
        L += ["", "## Full system: ablation (test)", "",
              f"Full system: {fs['labels']['parser']['full']}, extended representation, "
              f"{fs['levels']['executor']['full']} executor. Baseline: "
              f"{fs['labels']['parser']['baseline']}, LaSP representation, LaSP executor. "
              "Δ = full − column. Causes: % of that column's failures (numbers as in "
              "the failure table).", ""]
        head, body = ablation_rows_flipped(fs, tex=False)
        L += md_table(head, body)
    L += ["", "## Causes of the full system's test failures", ""]
    f = t.get("failure_summary") or {}
    if f:
        L += [f"{f['n_failures']} failures of {f['n_rows']} rows "
              f"(accuracy {f['accuracy']}%). A term favours the chosen object when "
              "it scores it above the target.", ""]
    L += md_table(["#", "Cause", "n", "% failures", "% rows"],
                  [[CAUSE_NUMBER[r["cause"]], r["label"], str(r["n"]),
                    fmt(r["pct_of_failures"]), fmt(r["pct_of_rows"])]
                   for r in t["failures"] if r["cause"] != "unexplained" or r["n"]])
    L += ["", "## Causes of the baseline's dev failures (LaSP: GPT-4o parses, LaSP "
          "encoders and executor; before any intervention)", ""]
    f = t.get("failure_summary_dev_baseline") or {}
    if f:
        L += [f"{f['n_failures']} failures of {f['n_rows']} rows "
              f"(accuracy {f['accuracy']}%).", ""]
    L += md_table(["#", "Cause", "n", "% failures", "% rows"],
                  [[CAUSE_NUMBER[r["cause"]], r["label"], str(r["n"]),
                    fmt(r["pct_of_failures"]), fmt(r["pct_of_rows"])]
                   for r in t.get("failures_dev_baseline", [])
                   if r["cause"] != "unexplained" or r["n"]])
    if inp.missing:
        L += ["", "## Missing inputs", ""]
        for key, m in inp.missing.items():
            L += [f"- {key}: `{m['path']}`"
                  + (f" (stale: {m['stale']})" if m.get("stale") else ""),
                  *[f"  `{line.strip()}`" for line in m["command"].split("\n")]]
    return "\n".join(L) + "\n"


def config_label(on, tex=True) -> str:
    if not on:
        return "Baseline"
    if len(on) == 3:
        return "Full system"
    short = {"parser": "P", "representation": "R", "executor": "E"}
    return " + ".join(["Baseline", *[short[f] for f in on]]).replace("Baseline + ", "+ ")


def interaction_rows(fs, tex=True) -> list[list[str]]:
    rows = fs["configurations"]
    acc = {k: [(r.get("strata") or {}).get(k, r["accuracy_pp"] if k == "overall" else None)
               for r in rows] for k in STRATA}
    marks = {k: best_marks(v) for k, v in acc.items()}
    out = []
    for i, r in enumerate(rows):
        vs, ia = r.get("vs_baseline") or {}, r.get("interaction") or {}
        out.append([config_label(r["on"], tex),
                    *[bold(fmt(acc[k][i]), marks[k][i], tex) for k in STRATA],
                    fmt(vs.get("delta_pp"), signed=True) if vs else "--",
                    p_fmt(vs.get("p_exact")) if vs else "--",
                    fmt(ia.get("delta_pp"), signed=True) if ia else "--",
                    p_fmt(ia.get("p_holm")) if ia else "--"])
    return out


def ablation_rows_flipped(fs, tex=True) -> tuple[list[str], list[list[str]]]:
    """Rows = measures and causes, columns = the five systems."""
    rows = fs["ablation"]
    head = ["", *[full_system.ROW_SHORT[r["row"]] for r in rows]]

    reported = [bool(r.get("cost_reported")) for r in rows]
    mark = ("$^\\ddagger$" if tex else " ‡")

    def line(label, values, digits=2, mode=None, signed=False, cost=False):
        # A cost LaSP reported (not measured here) is shown, marked, never bolded
        compare = [None if cost and rep else v for v, rep in zip(values, reported)]
        marks = best_marks(compare, mode, digits) if mode else [False] * len(values)
        return [label, *[(bold(fmt(v, digits, signed), m, tex)
                          + (mark if cost and rep else "")) if v is not None else "--"
                         for v, m, rep in zip(values, marks, reported)]]

    body = [line("Accuracy (%)", [r.get("accuracy_pp") for r in rows], mode="max"),
            line("Δ (pp)", [(r.get("vs_full") or {}).get("full_minus_row_pp")
                            for r in rows], signed=True),
            ["p", *[p_fmt((r.get("vs_full") or {}).get("p_exact")) if r.get("vs_full")
                    else "--" for r in rows]],
            line("Time (s)", [r.get("time_s") for r in rows], mode="min", cost=True),
            line("Tokens", [r.get("tokens") for r in rows], digits=0, mode="min", cost=True),
            ["Failures (n)", *[str(r["n_failures"]) if r.get("n_failures") is not None
                               else "--" for r in rows]]]
    for c in full_system.cause_columns(fs):
        body.append(line(f"{CAUSE_NUMBER[c]} (%)",
                         [(r.get("causes_pct_of_failures") or {}).get(c) for r in rows],
                         digits=1))
    return head, body


def tex_escape(s: str) -> str:
    return (str(s).replace("\\", r"\textbackslash{}").replace("&", r"\&")
            .replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")
            .replace("←", r"$\leftarrow$").replace("<-", r"$\leftarrow$")
            .replace("Δ", r"$\Delta$").replace("−", "$-$").replace("→", r"$\rightarrow$")
            .replace("->", r"$\rightarrow$"))


def render_tex(t, args) -> str:
    L = ["% Generated by experiments/paper/results.py -- do not edit by hand",
         "% \\usepackage{booktabs}", ""]

    # Table: parsers. Bold = best of our parsers (LaSP's reference row excluded)
    ours = [r for r in t["parser"] if r["source"] == "this work"]
    timed = [r if not r.get("cost_reported") else {**r, "tokens": None, "time_s": None}
             for r in ours]
    marks = {k: best_marks([r[k] for r in ours], digits=1) for k in STRATA}
    marks["tokens"] = best_marks([r["tokens"] for r in timed], "min", 0)
    marks["time_s"] = best_marks([r["time_s"] for r in timed], "min")
    L += [r"\begin{table}[t]", r"\centering",
          r"\caption{Visual grounding accuracy (\%) on Nr3D test per semantic parser, "
          r"with tokens and grounding time per query. Best in bold.}",
          r"\label{table:parser}",
          r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lrrrrrrr}", r"\toprule",
          r"Parser & Overall & Easy & Hard & VD & VI & Tokens & Time (s) \\", r"\midrule"]
    j = 0
    for i, r in enumerate(t["parser"]):
        if i == 3:
            L.append(r"\midrule")
        if r["source"] != "this work":
            cells = [fmt(r[k], 1) for k in STRATA] + [
                "–" if r["tokens"] is None else f"{r['tokens']:.0f}", fmt(r["time_s"])]
            label = tex_escape(r["label"]) + "$^\\dagger$"
        else:
            dag = "$^\\ddagger$" if r.get("cost_reported") else ""
            cells = [bold(fmt(r[k], 1), marks[k][j]) for k in STRATA] + [
                bold("–" if r["tokens"] is None else f"{r['tokens']:.0f}",
                     marks["tokens"][j]) + dag,
                bold(fmt(r["time_s"]), marks["time_s"][j]) + dag]
            label = tex_escape(r["label"])
            j += 1
        L.append(" & ".join([label, *cells]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}",
          r"\\[2pt]{\footnotesize $^\dagger$Reported by LaSP~\cite{lasp} (GT labels, "
          r"without VLM); its own representation and executor. $^\ddagger$LaSP's "
          r"programs scored in our system; tokens and time as reported by "
          r"LaSP~\cite{lasp} (GPT-4o API, RTX 4090).}", r"\end{table}", ""]

    # Table: executor
    ex = t["executor"]
    cols = ("dev", "test_overall")
    marks = {c: best_marks([r.get(c) for r in ex]) for c in cols}
    L += [r"\begin{table}[t]", r"\centering",
          r"\caption{Executor calibration: accuracy (\%) on Nr3D dev and test. "
          r"$s$: CLIP logit scale of the category term (inverse softmax temperature; "
          r"LaSP uses 100). $^*$Selected on dev.}",
          r"\label{table:executor}", r"\begin{tabular}{lrrr}", r"\toprule",
          r"Mapping & $s$ & Dev & Test \\", r"\midrule"]
    prev = None
    for i, r in enumerate(ex):
        if prev is not None and r["category_scale"] != prev and r["arm"] != "lasp_raw_softmax":
            L.append(r"\midrule")
        prev = r["category_scale"]
        L.append(" & ".join([tex_escape(r["label"]) + ("$^*$" if r.get("selected") else ""),
                             f"{r['category_scale']:g}",
                             *[bold(fmt(r.get(c)), marks[c][i]) for c in cols]]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # Table: scene encoders (dev)
    enc = t["encoders"]
    marks = best_marks([r["accuracy"] for r in enc])
    L += [r"\begin{table}[t]", r"\centering",
          r"\caption{Scene-encoder interventions on Nr3D dev, each added alone to "
          r"the baseline (all interventions off). $\Delta$ = row $-$ baseline, in "
          r"percentage points; $p$: exact McNemar, Holm-corrected.}",
          r"\label{table:encoders}", r"\small", r"\begin{tabular}{@{}lrrr@{}}",
          r"\toprule", r"Representation & Acc. & $\Delta$ & $p$ \\", r"\midrule"]
    for r, m in zip(enc, marks):
        if r["arm"] == "all":
            L.append(r"\midrule")
        label = {"baseline": "Baseline", "all": "All interventions"}.get(
            r["arm"], tex_escape(r["label"]))
        L.append(" & ".join([label, bold(fmt(r["accuracy"]), m),
                             fmt(r["delta"], signed=True) if r["delta"] is not None else "--",
                             p_fmt(r["p"]) if r["p"] is not None else "--"]) + r" \\")
        if r["arm"] == "baseline":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    fs = t.get("full_system") or {}
    # Table: interactions (every configuration, from the baseline up)
    if fs.get("configurations"):
        L += [r"\begin{table*}[t]", r"\centering",
              r"\caption{Every combination of the three interventions on Nr3D test "
              r"(P = parser, R = scene encoders, E = executor). Baseline: "
              + tex_escape(fs["labels"]["parser"]["baseline"])
              + (r" with LaSP's encoders and executor, i.e.\ LaSP without its VLM step. "
                 if fs["levels"]["parser"]["baseline"] == "lasp_gpt4o"
                 else r" with LaSP's encoders and executor. ")
              + r"$\Delta$ = row $-$ "
              r"baseline (pp), exact McNemar. Interaction = $\Delta$ minus the sum of "
              r"the $\Delta$s of its interventions added alone (positive: they gain "
              r"more together); exact sign-flip, Holm-corrected. Best in bold.}",
              r"\label{table:interactions}", r"\small",
              r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
              r"Configuration & Overall & Easy & Hard & VD & VI & $\Delta$ & $p$ & "
              r"Interaction & $p$ \\", r"\midrule"]
        for i, row in enumerate(interaction_rows(fs)):
            if i in (1, 4, 7):
                L.append(r"\midrule")
            L.append(" & ".join(row) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

    # Table: ablation, flipped (rows = measures and causes, columns = systems)
    if fs.get("ablation"):
        head, body = ablation_rows_flipped(fs)
        L += [r"\begin{table}[t]", r"\centering",
              r"\caption{Ablation of the full system on Nr3D test: each column sets "
              r"one intervention to its baseline level (P = parser, R = scene encoders, "
              r"E = executor). $\Delta$ = full system $-$ column (pp), exact McNemar. "
              r"C1--C6: share of that column's failures per cause, numbered as in "
              r"Table~\ref{table:failures}. Best in bold. $^\ddagger$As reported by "
              r"LaSP~\cite{lasp} for its GPT-4o parser (GPT-4o API, RTX 4090).}",
              r"\label{table:full_ablation}", r"\small",
              r"\begin{tabular}{@{}l" + "r" * (len(head) - 1) + r"@{}}", r"\toprule",
              " & ".join(head) + r" \\", r"\midrule"]
        for i, row in enumerate(body):
            if row[0] == "Failures (n)":
                L.append(r"\midrule")
            L.append(" & ".join([tex_escape(row[0]), *row[1:]]) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # Table: failure causes, numbered
    f = t.get("failure_summary") or {}
    n_fail = f.get("n_failures")
    L += [r"\begin{table}[t]", r"\centering",
          r"\caption{Cause of each grounding failure of the full system on Nr3D test"
          + (f" ($n = {n_fail:,}$)".replace(",", "{,}") if n_fail else "")
          + r". A term favours the chosen object when it scores that object above "
          r"the target. Conditions are relations and colour.}",
          r"\label{table:failures}", r"\small", r"\begin{tabular}{@{}llrr@{}}",
          r"\toprule", r"\# & Cause & $n$ & \% \\", r"\midrule"]
    for r in t["failures"]:
        if r["cause"] == "unexplained" and r["n"] == 0:
            continue
        L.append(" & ".join([CAUSE_NUMBER[r["cause"]], tex_escape(r["label"]), str(r["n"]),
                             fmt(r["pct_of_failures"], 1)]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # Table: failure causes of the baseline on dev (before the interventions)
    f = t.get("failure_summary_dev_baseline") or {}
    n_fail = f.get("n_failures")
    L += [r"\begin{table}[t]", r"\centering",
          r"\caption{Cause of each grounding failure of the baseline, LaSP without "
          r"its VLM step (GPT-4o with LaSP's prompt, LaSP's encoders and executor), "
          r"on Nr3D dev"
          + (f" ($n = {n_fail:,}$)".replace(",", "{,}") if n_fail else "")
          + r". Causes as in Table~\ref{table:failures}.}",
          r"\label{table:failures_dev_baseline}", r"\small",
          r"\begin{tabular}{@{}llrr@{}}",
          r"\toprule", r"\# & Cause & $n$ & \% \\", r"\midrule"]
    for r in t.get("failures_dev_baseline", []):
        if r["cause"] == "unexplained" and r["n"] == 0:
            continue
        L.append(" & ".join([CAUSE_NUMBER[r["cause"]], tex_escape(r["label"]), str(r["n"]),
                             fmt(r["pct_of_failures"], 1)]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full-parser", default=None,
                    help="default: the best distilled student on dev (grid selection)")
    ap.add_argument("--baseline-parser", default=None,
                    help="default: the full parser's own teacher, zero-shot")
    ap.add_argument("--full-executor", choices=["auto", "thesis", "selected"],
                    default="auto",
                    help="auto: the dev-selected mapping if its cross-validated dev "
                         "accuracy beats all-sigmoid, else all-sigmoid")
    ap.add_argument("--no-grammar", action="store_true")
    ap.add_argument("--own-gpt4o", action="store_true",
                    help="use our own teacher_gpt4o arm instead of LaSP's numbers")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)

    study, fs_missing = full_system.build(args.full_parser, args.baseline_parser,
                                          args.full_executor)
    args.full_parser = study["levels"]["parser"]["full"]
    args.executor = study["levels"]["executor"]["full"]
    data, inp = gather(args)
    for m in fs_missing:
        inp.missing.setdefault(m["key"], {"path": m["path"], "command": m["command"]})
    singles, effects = ablation_rows(data)
    failures, failure_summary = failure_rows(data)
    failures_dev, failure_summary_dev = failure_rows_dev_baseline(data)
    tables = {"parser": parser_table(data, args), "encoders": encoder_table(data, args),
              "executor": executor_table(data), "ablation": singles, "effects": effects,
              "failures": failures, "failure_summary": failure_summary,
              "failures_dev_baseline": failures_dev,
              "failure_summary_dev_baseline": failure_summary_dev,
              "full_system": study}
    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    md = render_md(tables, inp, args)
    (out / "results.md").write_text(md)
    (out / "tables.tex").write_text(render_tex(tables, args))
    (out / "inputs.json").write_text(json.dumps(
        {"used": inp.used, "missing": inp.missing, "lasp_reference": [LASP_GPT4O, LASP_GPT4O_VLM],
         "tables": tables}, indent=2) + "\n")
    print(md)
    if inp.missing:
        print(f"{len(inp.missing)} inputs missing; their commands are listed above "
              "(training env for parses/timing, evaluation env for scoring)")
    print(f"wrote {_rel(out / 'results.md')}, tables.tex and inputs.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
