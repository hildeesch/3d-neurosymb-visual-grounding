"""Encoder leave-one-out: program rewrites, setting switches and the report."""
import json

import torch

from experiments.representation import encoder_ablation as E
from grounding.representation import build, label_map
from grounding.resolution import resolver

PROGRAM = {"category": "chair", "color": "red", "relations": [
    {"relation_name": "isolated", "negative": False, "objects": []},
    {"relation_name": "near", "negative": False, "objects": [
        {"category": "table", "color": "black", "relations": [
            {"relation_name": "isolated", "negative": False, "objects": []}]}]}]}


def test_rewrites_leave_the_input_alone():
    out = E.strip_colour(PROGRAM)
    assert "color" not in out and "color" not in out["relations"][1]["objects"][0]
    assert PROGRAM["color"] == "red"
    out = E.drop_relation(PROGRAM, "isolated")
    assert [r["relation_name"] for r in out["relations"]] == ["near"]
    assert out["relations"][0]["objects"][0]["relations"] == []
    assert len(PROGRAM["relations"]) == 2


def test_category_setting_restores():
    before = (label_map.LABEL_COLUMN, build.CATEGORY_LOGIT_SCALE, build.CATEGORY_NORM)
    with E.category_setting(labels="raw", logit_scale=100.0, norm="sum"):
        assert label_map.current_column() == "raw"
        assert build.CATEGORY_LOGIT_SCALE == 100.0 and build.CATEGORY_NORM == "sum"
    assert (label_map.LABEL_COLUMN, build.CATEGORY_LOGIT_SCALE, build.CATEGORY_NORM) == before


def test_arms_and_settings():
    add = E.arms_for("add")
    assert add["baseline"] == frozenset() and add["all"] == frozenset(E.INTERVENTIONS)
    assert all(add[f"+{i}"] == {i} for i in E.INTERVENTIONS)
    rem = E.arms_for("remove", only=["colour"])
    assert set(rem) == {"full", "-colour"}
    assert rem["-colour"] == frozenset(E.INTERVENTIONS) - {"colour"}
    assert E.category_kwargs(frozenset()) == {"labels": "raw", "logit_scale": 100.0,
                                              "norm": "sum"}
    assert E.category_kwargs(frozenset({"label_map"})) == {"logit_scale": 100.0,
                                                           "norm": "sum"}
    assert E.category_kwargs(frozenset({"label_map", "category"})) == {}
    out = E.rewrite(PROGRAM, frozenset({"isolation"}))
    assert "color" not in out and out["relations"][0]["relation_name"] == "isolated"
    assert E.rewrite(None, frozenset()) is None


def test_report(tmp_path, monkeypatch):
    from experiments.executor import runner as R
    n = 4
    rel_num = {"near": 1, "isolated": 0}
    concepts = {"chair": torch.tensor([0.5, 0.5, 1e-9, 1e-9]),
                "table": torch.tensor([1e-9, 1e-9, 1.0, 1e-9]),
                "near": torch.full((n, n), 0.5).fill_diagonal_(0),
                "isolated": torch.tensor([0.4, 0.6, 0.5, 0.5]),
                "color:red": torch.tensor([0.9, 0.1, 0.5, 0.5])}
    rows = [{"row_idx": i, "scan_id": "s", "target_id": 10, "json_obj": PROGRAM}
            for i in range(3)] + [{"row_idx": 3, "scan_id": "s", "target_id": 10,
                                   "json_obj": None}]

    def scene_rows(rs, _programs_of, **kw):
        for r in rs:
            yield r, concepts, torch.arange(n), [10, 11, 12, 13]

    def default_score(config, representation="extended"):
        return lambda prog, c, v: resolver.parse("", prog, c, v, rel_num=rel_num,
                                                 valid_relations=rel_num.keys(),
                                                 config=config)
    monkeypatch.setattr(R, "scene_rows", scene_rows)
    monkeypatch.setattr(R, "default_score", default_score)
    monkeypatch.setattr(R, "load_all_rows", lambda _p: rows)
    monkeypatch.setattr(R, "strata", lambda rs, split: {r["row_idx"]: (False, True)
                                                        for r in rs})
    monkeypatch.setattr(E, "sha256", lambda _p: "x")
    monkeypatch.setattr(E, "lasp_wall_features", None)   # no wall here
    assert E.main(["--parses", "data/parses/dev/x.jsonl", "--out", str(tmp_path),
                   "--only", "colour", "isolation", "rank", "--n-boot", "100"]) == 0
    report = json.loads((tmp_path / "x.json").read_text())
    arms = report["arms"]
    assert report["mode"] == "add" and report["reference"] == "baseline"
    assert set(arms) == {"baseline", "+colour", "+isolation", "+rank", "all"}
    assert arms["baseline"]["accuracy"]["overall"]["total"] == 4
    # baseline: no colour, no isolation -> the two chairs tie; colour alone wins
    assert arms["+colour"]["delta"]["estimate_pp"] > 0
    assert "p_holm" in arms["+colour"]["delta"]
    # isolation alone favours the other chair
    assert arms["+isolation"]["accuracy"]["overall"]["accuracy_pp"] == 0.0

    assert E.main(["--parses", "data/parses/dev/x.jsonl", "--out", str(tmp_path),
                   "--mode", "remove", "--only", "colour", "--n-boot", "100"]) == 0
    rem = json.loads((tmp_path / "x_remove.json").read_text())
    assert rem["arms"]["-colour"]["delta"]["estimate_pp"] == 75.0
