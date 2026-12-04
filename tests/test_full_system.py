"""The full-system ablation and interaction study, from synthetic result files."""
import json

import numpy as np

from experiments.ablation import design as D
from experiments.paper import full_system as F

FULL, BASE = "student_coder_from_qwen_coder", "teacher_qwen_coder"


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) if not isinstance(data, str) else data)


def setup(tmp_path, monkeypatch, *, executor="thesis"):
    res = tmp_path / "artifacts" / "results"
    monkeypatch.setattr(F, "RESULTS", res)
    monkeypatch.setattr(F, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(F, "ABLATION", res / "ablation" / "test_tree_v1")
    rng = np.random.default_rng(0)
    keys = list(range(200))
    cells = {}
    for p in (FULL, BASE):
        for r in ("extended", "lasp"):
            for e in (executor, "lasp"):
                cell = D.Cell(p, r, e)
                bonus = (p == FULL) * 0.05 + (r == "extended") * 0.04 + (e != "lasp") * 0.03
                hits = rng.random(200) < 0.55 + bonus
                dump = res / "ablation" / "test_tree_v1" / "cells" / f"{cell.name}.jsonl"
                write(dump, "".join(json.dumps({"dataset_idx": k, "correct": bool(h)}) + "\n"
                                    for k, h in zip(keys, hits)))
                cells[cell.name] = {"cell": {"parser": p, "representation": r, "executor": e},
                                    "dump": str(dump.relative_to(tmp_path)),
                                    "scores": {"overall": {"correct": int(hits.sum()),
                                                           "total": 200}}}
    write(res / "ablation" / "test_tree_v1" / F.MANIFEST,
          {"population": keys, "cells": cells})
    return res


def test_ablation_rows_interactions_and_missing(tmp_path, monkeypatch):
    res = setup(tmp_path, monkeypatch)
    study, missing = F.build(FULL, BASE, "thesis", n_boot=200)
    assert study["levels"]["parser"] == {"full": FULL, "baseline": BASE}
    rows = {r["row"]: r for r in study["ablation"]}
    assert list(rows) == ["full", "parser", "representation", "executor", "baseline"]
    assert rows["parser"]["cell"] == f"{BASE}__extended__thesis"
    assert rows["representation"]["cell"] == f"{FULL}__lasp__thesis"
    assert rows["executor"]["cell"] == f"{FULL}__extended__lasp"
    assert rows["baseline"]["cell"] == f"{BASE}__lasp__lasp"
    assert "vs_full" not in rows["full"] and "vs_full" in rows["baseline"]
    assert len(study["interactions"]) == 7
    assert all("p_holm" in e for e in study["interactions"] if e["order"] >= 2)
    keys = {m["key"] for m in missing}
    assert f"failures:{FULL}__extended__thesis" in keys
    assert f"grounding:{BASE}__lasp__lasp" in keys and f"tokens:{BASE}" in keys
    cmd = next(m["command"] for m in missing if m["key"] == f"grounding:{BASE}__lasp__lasp")
    assert "--representation lasp --executor lasp --grounding-only" in cmd

    # supply the per-cell inputs for one row
    stem = "nr3d_test_teacher_qwen_coder_tree_v1_ext"
    write(res / "error_analysis" / f"{stem}__lasp__lasp" / "report.json",
          {"n_failures": 80, "attribution": {"table": [
              {"cause": "tie", "n": 8, "pct_of_failures": 10.0},
              {"cause": "class", "n": 32, "pct_of_failures": 40.0},
              {"cause": "conditions", "n": 40, "pct_of_failures": 50.0}]}})
    write(res / "efficiency" / "tokens" / f"{stem}.json",
          {"per_query": {"total": {"mean": 1500.0}}})
    sample = {"seed": 0, "n": 200}
    write(res / "efficiency" / "time" / f"{BASE}.json",
          {"sample": sample, "summary": {"parse_s": {"mean": 3.0}}})
    write(res / "efficiency" / "time" / f"{BASE}__lasp__lasp_grounding.json",
          {"sample": sample, "summary": {"grounding_s": {"mean": 0.25}}})
    study, missing = F.build(FULL, BASE, "thesis", n_boot=200)
    base = {r["row"]: r for r in study["ablation"]}["baseline"]
    assert base["time_s"] == 3.25 and base["tokens"] == 1500.0
    assert base["causes_pct_of_failures"] == {"tie": 10.0, "class": 40.0,
                                              "conditions": 50.0}
    assert F.cause_columns(study) == ["tie", "class", "conditions"]


def test_missing_cells_give_the_ablation_command(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch, executor="thesis")
    study, missing = F.build(FULL, BASE, "selected", n_boot=200)
    m = next(m for m in missing if m["key"] == "full_system_cells")
    assert m["command"].endswith(f"--parsers {FULL} {BASE} --executors selected lasp")
    assert study["interactions"] == []


def test_defaults_pick_best_dev_student_and_executor(tmp_path, monkeypatch):
    res = setup(tmp_path, monkeypatch)
    from experiments.parser_adaptation import teacher_student_grid as grid
    accs = {"student": 0.63, "student_coder": 0.64, FULL: 0.66,
            "student_from_qwen_coder": 0.65}
    for pair in grid.pairs():
        write(tmp_path / pair.selection, {"selected": "run", "arms": [
            {"name": "run", "accuracy": accs[pair.name]}]})
    write(res / "executor" / f"search_nr3d_dev_{FULL}_tree_v1_ext.json",
          {"cross_validation": {"selected_pp": 64.0, "all_sigmoid_pp": 63.5},
           "selected": {"softmax": ["far"]}})
    levels = F.resolve()
    assert levels["parser"] == (FULL, "lasp_gpt4o")      # LaSP's own parses by default
    assert levels["executor"] == ("selected", "lasp")
    write(res / "executor" / f"search_nr3d_dev_{FULL}_tree_v1_ext.json",
          {"cross_validation": {"selected_pp": 63.0, "all_sigmoid_pp": 63.5},
           "selected": {"softmax": []}})
    assert F.resolve()["executor"][0] == "thesis"


def test_reads_the_ablation_tools_manifest():
    from experiments.ablation import cli
    assert F.MANIFEST == cli.MANIFEST


def test_configurations_and_interactions(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    study, _ = F.build(FULL, BASE, "thesis", n_boot=200)
    conf = study["configurations"]
    assert [tuple(r["on"]) for r in conf] == list(F.COMBOS)
    assert conf[0]["cell"] == f"{BASE}__lasp__lasp" and "vs_baseline" not in conf[0]
    assert conf[-1]["cell"] == f"{FULL}__extended__thesis"
    d = {tuple(r["on"]): r for r in conf}
    singles = sum(d[(f,)]["vs_baseline"]["delta_pp"] for f in F.COMPONENTS)
    full = d[F.COMPONENTS]
    # interaction of the full system = its delta minus the three single deltas
    assert abs(full["interaction"]["delta_pp"]
               - (full["vs_baseline"]["delta_pp"] - singles)) < 1e-9
    pr = d[("parser", "representation")]
    assert abs(pr["interaction"]["delta_pp"]
               - (pr["vs_baseline"]["delta_pp"] - d[("parser",)]["vs_baseline"]["delta_pp"]
                  - d[("representation",)]["vs_baseline"]["delta_pp"])) < 1e-9
    assert sum("interaction" in r for r in conf) == 4
    assert all("p_holm" in r["interaction"] for r in conf if "interaction" in r)


def test_lasp_baseline_uses_reported_cost_and_needs_import(tmp_path, monkeypatch):
    lasp = "lasp_gpt4o"
    monkeypatch.setattr(F, "BASELINE_PARSER", lasp)
    res = tmp_path / "artifacts" / "results"
    monkeypatch.setattr(F, "RESULTS", res)
    monkeypatch.setattr(F, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(F, "ABLATION", res / "ablation" / "test_tree_v1")
    study, missing = F.build(FULL, None, "thesis", n_boot=200)
    assert study["levels"]["parser"]["baseline"] == lasp
    keys = {m["key"]: m for m in missing}
    assert keys["parses:lasp_gpt4o"]["command"].endswith("import_lasp_parses")
    assert f"grounding:{lasp}__lasp__lasp" not in keys      # cost is LaSP's reported
    assert f"tokens:{lasp}" not in keys
    base = {r["row"]: r for r in study["ablation"]}["baseline"]
    assert base["cell"] == f"{lasp}__lasp__lasp"
    assert base["tokens"] == 1200 and base["time_s"] == 2.1 and base["cost_reported"]
    assert keys["full_system_cells"]["command"].endswith(
        f"--parsers {FULL} {lasp} --executors thesis lasp")
