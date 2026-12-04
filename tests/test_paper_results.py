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
           "selected": {"softmax": ["far"]}})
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
    assert payload["tables"]["encoders"] == []         # its dev file is missing
    assert "encoder_ablation" in payload["missing"]
    ex = {r["arm"]: r for r in payload["tables"]["executor"]}
    assert ex["selected"]["dev_cv"] == 63.2 and ex["lasp_raw_softmax"]["dev_cv"] is None
    tex = (tmp_path / "paper" / "tables.tex").read_text()
    assert r"\label{table:parser}" in tex and "65.7" in tex
    assert "ablation" not in payload["missing"]
    assert "Class evidence favours the chosen object & 36" in tex
    fs = payload["tables"]["full_system"]
    assert fs["levels"]["parser"]["full"] == "student"     # no dev selection: default
    assert "full_system_cells" in payload["missing"]
