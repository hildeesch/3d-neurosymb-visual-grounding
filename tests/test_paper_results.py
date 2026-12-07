"""The Results tables: built from result files, LaSP's GPT-4o row, missing inputs."""
import json

from experiments.paper import results as P


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def strata(acc):
    return {s: {"correct": acc, "total": 100} for s in P.STRATA}


def test_tables_from_inputs_and_missing(tmp_path, monkeypatch):
    res = tmp_path / "artifacts" / "results"
    monkeypatch.setattr(P, "RESULTS", res)
    monkeypatch.setattr(P, "REPO_ROOT", tmp_path)

    # Nothing there yet: every table empty, every input listed with a command
    assert P.main(["--out", str(tmp_path / "paper")]) == 0
    missing = json.loads((tmp_path / "paper" / "inputs.json").read_text())["missing"]
    assert "ablation" in missing and "time:student" in missing
    assert "experiments.efficiency.grounding_time --arm student" in \
        missing["time:student"]["command"]
    md = (tmp_path / "paper" / "results.md").read_text()
    assert "GPT-4o (LaSP, w/o VLM)" in md and "65.7" in md

    cells = []
    for i, arm in enumerate(["student", "teacher_qwen"]):
        for rep, ex, acc in (("extended", "thesis", 64 + i), ("lasp", "lasp", 61 + i),
                             ("lasp", "thesis", 62), ("extended", "lasp", 63)):
            cells.append({"cell": f"{arm}__{rep}__{ex}", "parser": arm,
                          "representation": rep, "executor": ex,
                          "accuracy_pp": float(acc), "strata": strata(acc)})
    write(res / "ablation" / "test_tree_v1" / "ablation.json", {
        "cells": cells,
        "ablations": [{"cell": "student__lasp__thesis", "swapped": ["representation"],
                       "label": "representation=lasp", "delta_full_minus_ablated_pp": 2.0,
                       "ci95_pp": [1.0, 3.0], "wins": 30, "losses": 15, "p_exact": 0.01}],
        "factorial": [{"family": "distillation", "design": "parser[a|b] x executor[c|d]",
                       "effects": [{"effect": "parser", "order": 1, "estimate_pp": 1.0,
                                    "ci95_pp": [0, 2], "p_exact": 0.04}]}]})
    write(res / "efficiency" / "tokens" / "nr3d_test_student_tree_v1_ext.json",
          {"per_query": {"input": {"mean": 900.0}, "output": {"mean": 60.0},
                         "total": {"mean": 960.0}}})
    write(res / "efficiency" / "time" / "student.json",
          {"summary": {"total_s": {"mean": 0.41}, "parse_s": {"mean": 0.35}}})
    write(res / "executor" / "search_nr3d_dev_student_tree_v1_ext.json",
          {"dev": {"lasp_raw_softmax_pp": 60.0, "all_softmax_pp": 62.0,
                   "all_sigmoid_pp": 63.0, "selected_pp": 64.0},
           "cross_validation": {"all_softmax_pp": 62.0, "all_sigmoid_pp": 63.0,
                                "selected_pp": 63.2},
           "per_scale": {"100": {"category_scale": 100.0, "all_sigmoid_pp": 63.0,
                                 "all_softmax_pp": 62.0, "best_pp": 64.0,
                                 "best_softmax": ["far"]},
                         "50": {"category_scale": 50.0, "all_sigmoid_pp": 62.5,
                                "all_softmax_pp": 61.0, "best_pp": 63.1,
                                "best_softmax": []}},
           "selected": {"softmax": ["far"], "category_scale": 100.0}})
    # an encoder run from before the CLIP scale moved to the executor: stale
    write(res / "representation" / "encoder_ablation" / "nr3d_dev_student_tree_v1_ext.json",
          {"arms": {"baseline": {}, "+category": {}}})
    write(res / "error_analysis" / "nr3d_dev_lasp_gpt4o__lasp__lasp" / "report.json",
          {"n_rows": 3000, "accuracy": 62.0, "n_failures": 1140,
           "attribution": {"table": [{"cause": "conditions", "label": "Conditions "
                                      "favour the chosen object", "n": 1140,
                                      "pct_of_failures": 100.0, "pct_of_rows": 38.0}]}})
    write(res / "error_analysis" / "nr3d_test_student_tree_v1_ext" / "report.json",
          {"n_rows": 100, "accuracy": 64.0, "n_failures": 36,
           "attribution": {"table": [{"cause": "class", "label": "Class evidence "
                                      "favours the chosen object", "n": 36,
                                      "pct_of_failures": 100.0, "pct_of_rows": 36.0}]}})
    assert P.main(["--out", str(tmp_path / "paper")]) == 0
    payload = json.loads((tmp_path / "paper" / "inputs.json").read_text())
    rows = {r["arm"]: r for r in payload["tables"]["parser"]}
    assert rows["teacher_gpt4o"]["overall"] == 65.7 and rows["teacher_gpt4o"]["time_s"] == 2.1
    assert rows["student"]["overall"] == 64.0 and rows["student"]["lasp_overall"] == 61.0
    assert rows["student"]["tokens"] == 960.0 and rows["student"]["time_s"] == 0.41
    assert rows["teacher_qwen"]["overall"] == 65.0 and rows["teacher_qwen"]["tokens"] is None
    assert payload["tables"]["encoders"] == []         # its dev file is stale
    assert "category" in payload["missing"]["encoder_ablation"]["stale"]
    ex = {r["arm"]: r for r in payload["tables"]["executor"]}
    assert list(ex) == ["lasp_raw_softmax", "all_softmax", "all_sigmoid", "best",
                        "all_softmax@50", "all_sigmoid@50", "best@50"]
    assert ex["best"]["selected"] and not ex["best@50"]["selected"]
    assert ex["all_sigmoid@50"]["dev"] == 62.5 and ex["all_sigmoid@50"]["category_scale"] == 50
    dev_fail = payload["tables"]["failures_dev_baseline"]
    assert dev_fail[0]["n"] == 1140
    assert payload["tables"]["failure_summary_dev_baseline"]["n_rows"] == 3000
    tex = (tmp_path / "paper" / "tables.tex").read_text()
    assert r"\label{table:failures_dev_baseline}" in tex and "$n = 1{,}140$" in tex
    assert r"z-score + best sigmoid/softmax mix (dev)$^*$ & 100" in tex
    assert r"\label{table:parser}" in tex and "65.7" in tex
    assert "ablation" not in payload["missing"]
    assert "Class evidence favours the chosen object & 36" in tex
    fs = payload["tables"]["full_system"]
    assert fs["levels"]["parser"]["full"] == "student"     # no dev selection: default
    assert "full_system_cells" in payload["missing"]


def test_bold_and_flipped_rows():
    assert P.best_marks([1.0, 2.004, 2.0, None]) == [False, True, True, False]
    assert P.best_marks([3, 1, 1], "min", 0) == [False, True, True]
    assert P.bold("65.23", True) == r"\textbf{65.23}" and P.bold("–", True) == "–"
    fs = {"ablation": [
        {"row": "full", "accuracy_pp": 68.0, "time_s": 1.10, "tokens": 1299.2,
         "n_failures": 2389, "causes_pct_of_failures": {"tie": 0.7, "conditions": 72.7},
         "causes_n": {"tie": 16, "conditions": 1737}},
        {"row": "baseline", "accuracy_pp": 64.5, "time_s": 1.18, "tokens": 1303.0,
         "vs_full": {"full_minus_row_pp": 3.5, "p_exact": 1e-9}, "n_failures": 2658,
         "causes_pct_of_failures": {"tie": 4.8, "conditions": 76.1},
         "causes_n": {"tie": 127, "conditions": 2022}}]}
    head, body = P.ablation_rows_flipped(fs)
    assert head == ["", "Full", "Baseline"]
    rows = {r[0]: r for r in body}
    assert rows["Accuracy (%)"][1] == r"\textbf{68.00}"
    assert rows["Time (s)"][1] == r"\textbf{1.10}" and rows["Tokens"][2] == "1303"
    assert rows["Δ (pp)"][1] == "--" and rows["Δ (pp)"][2] == "+3.50"
    assert rows["C3 (%)"][1:] == ["0.7", "4.8"] and "C5 (%)" in rows
    assert P.CAUSE_NUMBER["class_and_conditions"] == "C6"


def test_lasp_parses_row_is_measured_with_reported_cost(tmp_path, monkeypatch):
    res = tmp_path / "artifacts" / "results"
    monkeypatch.setattr(P, "RESULTS", res)
    monkeypatch.setattr(P, "REPO_ROOT", tmp_path)
    cells = []
    for arm, acc in (("lasp_gpt4o", 66), ("student", 64)):
        for rep, ex, a in (("extended", "thesis", acc), ("lasp", "lasp", acc - 1)):
            cells.append({"cell": f"{arm}__{rep}__{ex}", "parser": arm,
                          "representation": rep, "executor": ex,
                          "accuracy_pp": float(a), "strata": strata(a)})
    write(res / "ablation" / "test_tree_v1" / "ablation.json",
          {"cells": cells, "ablations": [], "factorial": []})
    assert P.main(["--out", str(tmp_path / "paper"), "--full-parser", "student",
                   "--full-executor", "thesis"]) == 0
    rows = json.loads((tmp_path / "paper" / "inputs.json").read_text())["tables"]["parser"]
    lasp = rows[0]
    assert lasp["arm"] == "lasp_gpt4o" and lasp["overall"] == 66.0
    assert lasp["lasp_overall"] == 65.0 and lasp["cost_reported"]
    tex = (tmp_path / "paper" / "tables.tex").read_text()
    line = next(l for l in tex.splitlines() if l.startswith("GPT-4o (LaSP's parses)"))
    assert r"\textbf{66.0}" in line and r"1200$^\ddagger$" in line
