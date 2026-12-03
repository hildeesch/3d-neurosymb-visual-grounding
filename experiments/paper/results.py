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
    encoders   the scene-encoder leave-one-out, plus the whole LaSP
               representation from the ablation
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
                       + " ".join(p for p in PARSER_ROWS if p != "teacher_gpt4o"
                                  or args.own_gpt4o)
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
    full = Path(D.parses_for("student", not args.no_grammar))
    dev = Path("data/parses/dev/nr3d_dev_student_tree_v1_ext.jsonl")
    data["dev_parses"] = inp.get(
        "dev_parses", REPO_ROOT / (str(dev) + ".meta.json"),
        "python -m experiments.parser_adaptation.checkpoint_parses --arm student")
    data["search"] = inp.get(
        "executor_search", RESULTS / "executor" / f"search_{dev.stem}.json",
        f"python -m experiments.executor.mapping_search search --parses {dev}")
    data["confirm"] = inp.get(
        "executor_confirm", RESULTS / "executor" / f"confirm_{full.stem}.json",
        f"python -m experiments.executor.mapping_search confirm --confirm-on-test "
        f"--parses {full}")
    overrides = (" --norm-overrides artifacts/results/executor/selection.json"
                 if args.executor == "selected" else "")
    data["encoders"] = inp.get(
        "encoder_ablation", RESULTS / "representation" / "encoder_ablation" / f"{full.stem}.json",
        f"python -m experiments.representation.encoder_ablation --confirm-on-test "
        f"--parses {full}{overrides}")
    data["failures"] = inp.get(
        "failures", RESULTS / "error_analysis" / full.stem / "report.json",
        f"python -m experiments.error_analysis.categorise --confirm-on-test "
        f"--oracle-head --parses {full}{overrides}")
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
    rows = []
    enc = data.get("encoders")
    if enc:
        for arm, e in enc["arms"].items():
            c = e.get("full_minus_arm") or {}
            rows.append({"arm": arm, "label": e["label"],
                         "accuracy": e["accuracy"]["overall"]["accuracy_pp"],
                         "delta": c.get("estimate_pp"), "ci": c.get("ci95_pp"),
                         "p": c.get("p_holm", c.get("p_exact"))})
    ab = data.get("ablation")
    if ab:
        a = next((x for x in ab.get("ablations", [])
                  if x["swapped"] == ["representation"]), None)
        if a:
            rows.append({"arm": "lasp_representation",
                         "label": "all of the above -> LaSP representation (ablation)",
                         "accuracy": next(c["accuracy_pp"] for c in ab["cells"]
                                          if c["cell"] == a["cell"]),
                         "delta": a["delta_full_minus_ablated_pp"], "ci": a["ci95_pp"],
                         "p": a["p_exact"]})
    return rows


def executor_table(data) -> list[dict]:
    s, c = data.get("search"), data.get("confirm")
    names = [("lasp_raw_softmax", "LaSP softmax (no z-score)"),
             ("all_softmax", "z-score + softmax, all conditions"),
             ("all_sigmoid", "z-score + sigmoid, all conditions"),
             ("selected", "z-score + best sigmoid/softmax mix (dev)")]
    dev_key = {"lasp_raw_softmax": "lasp_raw_softmax_pp", "all_softmax": "all_softmax_pp",
               "all_sigmoid": "all_sigmoid_pp", "selected": "selected_pp"}
    rows = []
    for arm, label in names:
        row = {"arm": arm, "label": label,
               "dev": (s or {}).get("dev", {}).get(dev_key[arm]),
               "dev_cv": (s or {}).get("cross_validation", {}).get(dev_key[arm])
               if arm != "lasp_raw_softmax" else None}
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
    L += ["## Scene encoders (leave one out of the full system)", ""]
    L += md_table(["Arm", "Accuracy", "Δ full − arm (pp)", "95% CI", "p (Holm)"],
                  [[r["label"], fmt(r["accuracy"]), fmt(r["delta"], signed=True),
                    "–" if not r["ci"] else f"[{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]",
                    p_fmt(r["p"])] for r in t["encoders"]])
    L += ["", "## Executor calibration", ""]
    L += md_table(["Mapping", "Dev", "Dev (CV)", *[f"Test {h}" for h in STRATA_HEAD],
                   "Δ vs all-sigmoid", "p"],
                  [[r["label"], fmt(r["dev"]), fmt(r["dev_cv"]),
                    *[fmt(r.get(f"test_{s}")) for s in STRATA],
                    fmt(r.get("delta"), signed=True), p_fmt(r.get("p"))]
                   for r in t["executor"]])
    if t.get("selected_softmax") is not None:
        L += ["", f"Best mix (dev): softmax on {', '.join(t['selected_softmax']) or 'none'}; "
              "sigmoid on every other relation."]
    L += ["", "## Ablations of the full system", ""]
    L += md_table(["Ablated", "Δ full − ablated (pp)", "95% CI", "wins", "losses", "p"],
                  [[r["label"], fmt(r["delta"], signed=True),
                    f"[{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]", str(r["wins"]),
                    str(r["losses"]), p_fmt(r["p"])] for r in t["ablation"]])
    L += ["", "## Factorial effects", ""]
    L += md_table(["Family", "Design", "Effect", "Estimate (pp)", "95% CI", "p", "p (Holm)"],
                  [[r["family"], r["design"], r["effect"], fmt(r["estimate"], signed=True),
                    f"[{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]", p_fmt(r["p"]),
                    p_fmt(r["p_holm"])] for r in t["effects"]])
    L += ["", "## Causes of the full system's test failures", ""]
    f = t.get("failure_summary") or {}
    if f:
        L += [f"{f['n_failures']} failures of {f['n_rows']} rows "
              f"(accuracy {f['accuracy']}%). A term favours the chosen object when "
              "it scores it above the target.", ""]
    L += md_table(["Cause", "n", "% failures", "% rows"],
                  [[r["label"], str(r["n"]), fmt(r["pct_of_failures"]),
                    fmt(r["pct_of_rows"])] for r in t["failures"]])
    if inp.missing:
        L += ["", "## Missing inputs", ""]
        for key, m in inp.missing.items():
            L += [f"- {key}: `{m['path']}`", f"  `{m['command']}`"]
    return "\n".join(L) + "\n"


def tex_escape(s: str) -> str:
    return (str(s).replace("\\", r"\textbackslash{}").replace("&", r"\&")
            .replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")
            .replace("←", r"$\leftarrow$").replace("<-", r"$\leftarrow$")
            .replace("Δ", r"$\Delta$").replace("−", "$-$").replace("→", r"$\rightarrow$")
            .replace("->", r"$\rightarrow$"))


def render_tex(t, args) -> str:
    L = ["% Generated by experiments/paper/results.py -- do not edit by hand",
         "% \\usepackage{booktabs}", ""]
    L += [r"\begin{table}[t]", r"\centering",
          r"\caption{Visual grounding accuracy (\%) on Nr3D test per semantic parser, "
          r"with tokens and grounding time per query.}", r"\label{table:parser}",
          r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lrrrrrrr}", r"\toprule",
          r"Parser & Overall & Easy & Hard & VD & VI & Tokens & Time (s) \\", r"\midrule"]
    for i, r in enumerate(t["parser"]):
        if i == 3:
            L.append(r"\midrule")
        label = tex_escape(r["label"]) + ("$^\\dagger$" if r["source"] != "this work" else "")
        L.append(" & ".join([label, *[fmt(r[s], 1) for s in STRATA],
                             "–" if r["tokens"] is None else f"{r['tokens']:.0f}",
                             fmt(r["time_s"])]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}",
          r"\\[2pt]{\footnotesize $^\dagger$Reported by LaSP~\cite{lasp} (GT labels, "
          r"without VLM); its own representation and executor.}", r"\end{table}", ""]
    L += [r"\begin{table}[t]", r"\centering",
          r"\caption{Executor calibration: accuracy (\%) on Nr3D dev and test.}",
          r"\label{table:executor}", r"\begin{tabular}{lrrr}", r"\toprule",
          r"Mapping & Dev & Dev (CV) & Test \\", r"\midrule"]
    for r in t["executor"]:
        L.append(" & ".join([tex_escape(r["label"]), fmt(r["dev"]), fmt(r["dev_cv"]),
                             fmt(r.get("test_overall"))]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    L += [r"\begin{table}[t]", r"\centering",
          r"\caption{Scene encoders: each intervention removed from the full system "
          r"(Nr3D test).}", r"\label{table:encoders}", r"\begin{tabular}{lrrr}",
          r"\toprule", r"Arm & Acc. & $\Delta$ (pp) & $p$ \\", r"\midrule"]
    for r in t["encoders"]:
        L.append(" & ".join([tex_escape(r["label"]), fmt(r["accuracy"]),
                             fmt(r["delta"], signed=True), p_fmt(r["p"])]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    f = t.get("failure_summary") or {}
    n_fail = f.get("n_failures")
    L += [r"\begin{table}[t]", r"\centering",
          r"\caption{Cause of each grounding failure of the full system on Nr3D test"
          + (f" ($n = {n_fail:,}$)".replace(",", "{,}") if n_fail else "")
          + r". A term favours the chosen object when it scores that object above "
          r"the target. Conditions are relations and colour.}",
          r"\label{table:failures}", r"\small", r"\begin{tabular}{@{}lrr@{}}",
          r"\toprule", r"Cause & $n$ & \% \\", r"\midrule"]
    for r in t["failures"]:
        if r["cause"] == "unexplained" and r["n"] == 0:
            continue
        L.append(" & ".join([tex_escape(r["label"]), str(r["n"]),
                             fmt(r["pct_of_failures"], 1)]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--executor", choices=["thesis", "selected"], default="thesis",
                    help="the full system's executor level in the ablation "
                         "(selected = the dev-chosen per-relation mapping)")
    ap.add_argument("--no-grammar", action="store_true")
    ap.add_argument("--own-gpt4o", action="store_true",
                    help="use our own teacher_gpt4o arm instead of LaSP's numbers")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)

    data, inp = gather(args)
    singles, effects = ablation_rows(data)
    failures, failure_summary = failure_rows(data)
    tables = {"parser": parser_table(data, args), "encoders": encoder_table(data, args),
              "executor": executor_table(data), "ablation": singles, "effects": effects,
              "failures": failures, "failure_summary": failure_summary,
              "selected_softmax": (data.get("search") or {}).get("selected", {}).get("softmax")}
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
