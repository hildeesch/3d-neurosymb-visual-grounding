"""Failure categories, leave-one-out blame, cue bookkeeping, and the script."""
import csv
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from grounding.representation import label_map
from grounding.resolution import resolver
from grounding.resolution.failure_analysis import (classify, colour_words,
                                                   dropped_cues, program_cues)


@pytest.fixture(autouse=True)
def raw_labels(monkeypatch):
    """These tests use raw labels; the ScanNet label map has its own tests."""
    monkeypatch.setattr(label_map, "LABEL_COLUMN", "raw")


LABELS = ["chair", "chair", "chair", "table", "armchair"]


def cat(vec, name="chair"):
    return {"kind": "cat", "name": name, "vec": torch.tensor(vec), "depth": 0}


def rel(name, vec):
    return {"kind": "rel", "name": name, "vec": torch.tensor(vec), "depth": 0}


CHAIR = [0.33, 0.33, 0.33, 1e-9, 0.01]


def run(top, target=0, pred=1, meta=None):
    appearance = torch.minimum(torch.ones(5), top[0]["vec"])
    score = appearance.clone()
    for f in top[1:]:
        score = score * f["vec"]
    rels = [f for f in top if f["kind"] == "rel"]
    meta = meta or [{"negated": False, "multiplicity": None} for _ in rels]
    return classify(target=target, pred=pred, labels=LABELS, score=score, top=top,
                    rel_meta=meta)


def test_class_categories():
    assert run([cat([1e-9, 1e-9, 1e-9, 1.0, 1e-9], "table")], pred=3)["category"] == "wrong_head"
    out = run([cat([0.3, 0.3, 0.3, 1e-9, 0.3])], pred=4)
    assert out["category"] == "other_class" and out["pred_label"] == "armchair"
    assert run([cat(CHAIR)])["category"] == "underspecified"
    assert run([cat(CHAIR), rel("near", [0.5, 0.5, 0.2, 0.1, 0.1])])["category"] == "tie"
    assert run([cat(CHAIR)], target=0, pred=0)["category"] == "underspecified"


def test_evidence_categories_and_decisive():
    wrong = run([cat(CHAIR), rel("left", [0.2, 0.9, 0.5, 0.1, 0.1]),
                 rel("near", [0.5, 0.5, 0.5, 0.1, 0.1])],
                meta=[{"negated": False, "multiplicity": 3},
                      {"negated": True, "multiplicity": 1}])
    assert wrong["category"] == "conditions_wrong"
    assert wrong["against"] == ["left"]
    left = wrong["factors"][0]
    assert left["decisive"] is False          # without it the chairs tie
    assert set(left["tags"]) == {"view_dependent", "ambiguous_anchor"}
    assert wrong["factors"][1]["tags"] == ["negated"]

    lost = run([cat(CHAIR), rel("near", [0.8, 0.4, 0.1, 0.1, 0.1]),
                rel("on", [0.3, 0.9, 0.1, 0.1, 0.1])])
    assert lost["category"] == "outweighed"
    on = next(f for f in lost["factors"] if f["name"] == "on")
    near = next(f for f in lost["factors"] if f["name"] == "near")
    assert on["decisive"] is True and near["decisive"] is False


def test_decisive_needs_a_strict_win():
    # Without "left" the chairs tie; the argmax would pick index 0 = target,
    # but a tie broken by index order is not credited
    out = run([cat(CHAIR), rel("left", [0.2, 0.9, 0.1, 0.1, 0.1])])
    assert out["factors"][0]["decisive"] is False
    out = run([cat(CHAIR), rel("left", [0.2, 0.9, 0.1, 0.1, 0.1]),
               rel("near", [0.9, 0.5, 0.5, 0.1, 0.1])])
    assert next(f for f in out["factors"] if f["name"] == "left")["decisive"] is True


def test_cues():
    program = {"category": "chair", "relations": [
        {"relation_name": "against wall", "objects": []},
        {"relation_name": "near", "objects": [{"category": "table", "relations": [
            {"relation_name": "larger", "objects": []}]}]}]}
    assert program_cues(program) == {"against_wall", "near", "large"}
    dropped = dropped_cues("the big chair against the wall near the table in the corner",
                           program)
    assert "at_corner" in dropped and "near" not in dropped and "large" not in dropped
    assert colour_words("The dark brown chair, by the door.") == ["brown", "dark"]


def run_script(tmp_path, monkeypatch, *flags):
    from experiments.error_analysis import categorise as script

    n = 6
    labels = ["chair", "chair", "chair", "table", "table", "armchair"]
    obj_ids = [10, 11, 12, 13, 14, 15]
    g = torch.Generator().manual_seed(1)

    def category(name):
        return torch.softmax(100 * torch.tensor([float(l == name) for l in labels]), 0)
    concepts = {"chair": category("chair"), "table": category("table"),
                "near": torch.rand(n, n, generator=g),
                "against wall": torch.rand(n, generator=g)}
    concepts["near"].fill_diagonal_(0)
    rel_num = {"near": 1, "against wall": 0}
    tree = SimpleNamespace(
        parse=lambda _s, prog, c, v: resolver.parse("", prog, c, v, rel_num=rel_num,
                                                    valid_relations=rel_num.keys()),
        device=torch.device("cpu"),
        get_all_relations=lambda p: {"near", "against wall"},
        get_all_categories=lambda p: {"chair", "table"},
        get_all_features=lambda *a: concepts)
    scene = {"inst_labels": labels, "obj_ids": obj_ids, "pred_locs": [0] * n}
    monkeypatch.setattr(script, "load_tree", lambda _r: tree)
    monkeypatch.setattr(script, "get_all_colors", lambda p: set())
    monkeypatch.setattr(script.engine, "Scenes", lambda: SimpleNamespace(
        load=lambda s: scene, drop=lambda s: None))

    def row(i, program, target, sentence="the chair"):
        return {"row_idx": i, "scan_id": "s", "target_id": target, "sentence": sentence,
                "json_obj": program}
    near_table = {"category": "chair", "relations": [
        {"relation_name": "near", "objects": [{"category": "table", "relations": []}]}]}
    # The script predicts with the evaluator's torch.topk tie-break, which puts
    # index 1 first among three tied chairs: targets below are set so the
    # tied rows fail (row 1) or are fixed by the oracle head (row 2)
    rows = [row(0, None, 10),
            row(1, {"category": "chair", "relations": []}, 12, "the chair in the corner"),
            row(2, {"category": "table", "relations": []}, 11),
            row(3, near_table, 10), row(4, near_table, 11), row(5, near_table, 12)]
    parses = tmp_path / "p.jsonl"
    parses.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(sys, "argv", ["categorise", "--parses", str(parses),
                                      "--out", str(tmp_path / "out"), *flags])
    assert script.main() == 0
    return json.loads((tmp_path / "out" / "p" / "report.json").read_text())


def test_script_end_to_end(tmp_path, monkeypatch):
    report = run_script(tmp_path, monkeypatch)
    assert report["n_rows"] == 6
    cats = report["categories"]
    assert cats["no_program"]["n"] == 1 and cats["wrong_head"]["n"] == 1
    assert cats["underspecified"]["n"] == 1
    # Unencoded cues are counted by tree relation name
    assert ["corner", 1] in report["underspecified"]["top_unencoded_cues"]
    assert sum(v["n"] for v in cats.values()) == report["n_failures"]
    assert report["predicates"]["near"]["rows"] == 3
    with open(tmp_path / "out" / "p" / "failures.csv", encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == report["n_failures"]


def test_oracle_head(tmp_path, monkeypatch):
    report = run_script(tmp_path, monkeypatch, "--oracle-head")
    oracle = report["oracle_head"]
    # Row 2 asks for a table but the target is a chair; with "chair" as head the
    # three chairs tie and the top-k tie-break picks the target (index 1)
    assert oracle["by_failure_category"]["wrong_head"] == {
        "n": 1, "fixed_by_oracle": 1, "still_wrong": 0}
    assert oracle["fixed_by_oracle"] == 1 and oracle["broken_by_oracle"] == 0
    assert oracle["n"] == 5                       # the row without a program is excluded
    assert report["low_membership_rows"] == {"n": 1, "correct": 0, "failed": 1}


# --- outcome-based attribution ----------------------------------------------

from grounding.resolution.failure_analysis import (attribute, attribute_unscored,  # noqa: E402
                                                   cause_table, ORIGINS)


def argmax(v):
    return int(torch.argmax(v))


def attr(top, sentence, *, labels=LABELS, target=0, pred=None, meta=None,
         program=None, colour_mode="product"):
    appearance = torch.minimum(torch.ones(len(labels)), top[0]["vec"]) if top and \
        top[0]["kind"] == "cat" else torch.ones(len(labels))
    score = appearance.clone()
    for f in top[1:]:
        score = score * f["vec"]
    pred = argmax(score) if pred is None else pred
    rels = [f for f in top if f["kind"] == "rel"]
    meta = meta or [{"negated": False, "multiplicity": 1, "anchors": [], "ranked": False}
                    for _ in rels]
    return attribute(target=target, pred=pred, labels=labels, score=score, top=top,
                     rel_meta=meta, program=program or {"category": top[0]["name"]
                                                        if top else "corner"},
                     sentence=sentence, color_mode=colour_mode, predict=argmax)


def colour(name, vec):
    return {"kind": "color", "name": name, "vec": torch.tensor(vec), "depth": 0}


def test_class_cause_and_its_origins():
    table = cat([1e-9, 1e-9, 1e-9, 1.0, 1e-9], "table")
    out = attr([table], "the chair next to the table")
    assert (out["evidence"], out["origin"], out["component"]) == ("class", "wrong_head", "parser")
    assert out["decisive"] == ["class"] and out["rebuilt_ok"]
    assert out["cause"].startswith("class evidence favours the wrong candidate")

    labels = ["kitchen cabinet", "cabinet", "door"]
    out = attr([cat([0.01, 1.0, 1e-9], "cabinet")], "the cabinet by the door", labels=labels)
    assert (out["evidence"], out["origin"]) == ("class", "head_label_mismatch")
    out = attr([cat([0.6, 1.0, 1e-9], "cabinet")], "the cabinet by the door", labels=labels)
    assert out["origin"] == "near_synonym_labels" and out["component"] == "representation"
    out = attr([cat([1e-9, 1e-9, 1.0], "door")], "the nightstand by the door",
               labels=["cabinet", "lamp", "door"])
    assert out["origin"] == "synonym_not_label"


def test_condition_cause_origins_and_largest_deficit():
    left = rel("left", [0.2, 0.9, 0.5, 0.1, 0.1])
    assert attr([cat(CHAIR), left], "the chair on the left")["origin"] == "observer_frame"
    out = attr([cat(CHAIR), left], "facing the window, the chair on the left")
    assert (out["evidence"], out["origin"], out["term"]) == ("condition",
                                                            "observer_frame_stated", "left")
    near = rel("near", [0.2, 0.9, 0.5, 0.1, 0.1])
    assert attr([cat(CHAIR), near], "the chair on the left")["origin"] == "condition_not_stated"
    m = [{"negated": False, "multiplicity": 3, "anchors": ["table"], "ranked": False}]
    assert attr([cat(CHAIR), near], "the chair near the table", meta=m)["origin"] == \
        "ambiguous_anchor"
    m = [{"negated": False, "multiplicity": 1, "anchors": ["window"], "ranked": False}]
    assert attr([cat(CHAIR), near], "the chair near the window", meta=m)["origin"] == \
        "anchor_not_in_scene"
    m = [{"negated": False, "multiplicity": 1, "anchors": ["table"], "ranked": True}]
    assert attr([cat(CHAIR), near], "the chair closest to the table", meta=m)["origin"] == \
        "superlative"
    # Repair lifts only the target's own value, so a term is decisive only when
    # it is the one term the target trails on; trailing on two is "combined"
    small = rel("near", [0.5, 0.6, 0.1, 0.1, 0.1])
    big = rel("left", [0.1, 0.9, 0.1, 0.1, 0.1])
    out = attr([cat(CHAIR), small, big], "the chair near the table on the left")
    assert out["evidence"] == "combined" and out["terms_below"] == ["near", "left"]
    helps = rel("far", [0.9, 0.5, 0.1, 0.1, 0.1])
    out = attr([cat(CHAIR), helps, big], "the chair far from the table on the left")
    assert out["term"] == "left" and out["decisive"] == ["left"]


def test_colour_cause_origins():
    red = colour("red", [0.1, 0.9, 0.5, 0.1, 0.1])
    assert attr([cat(CHAIR), red], "the chair by the door")["origin"] == "colour_not_stated"
    assert attr([cat(CHAIR), red], "the red chair")["origin"] == "colour_encoder"
    out = attr([cat(CHAIR), red], "the chair by the red table")
    assert (out["evidence"], out["origin"]) == ("colour", "colour_misattached")


def test_combined_tie_and_unscored():
    a = rel("near", [0.5, 0.7, 0.1, 0.1, 0.1])
    b = rel("left", [0.5, 0.7, 0.1, 0.1, 0.1])
    c = rel("far", [0.3, 0.25, 0.1, 0.1, 0.1])
    # target loses only through near and left together
    out = attr([cat(CHAIR), a, b, c], "the chair near the table on the left far from x")
    assert (out["evidence"], out["origin"]) == ("combined", "several_conditions")

    out = attr([cat(CHAIR)], "the chair in the corner", pred=1)
    assert (out["evidence"], out["origin"]) == ("tie", "dropped_cue")
    assert "corner" in out["dropped_cues"]      # ("in" also reads as near: lexical)
    assert attr([cat(CHAIR)], "the chair", pred=1)["origin"] == "no_cue"
    tied = rel("near", [0.5, 0.5, 0.1, 0.1, 0.1])
    assert attr([cat(CHAIR), tied], "the chair near x", pred=1)["origin"] == "equal_conditions"

    assert attribute_unscored(None)["origin"] == "no_json"
    assert attribute_unscored("arity")["origin"] == "invalid_tree"
    assert attribute_unscored("execution_error")["evidence"] == "execution_error"
    assert attr([], "the corner", pred=1)["evidence"] == "no_class_evidence"


def test_cause_table_and_vocabulary():
    atts = [attribute_unscored(None), attribute_unscored(None),
            attr([cat(CHAIR), rel("left", [0.2, 0.9, 0.5, 0.1, 0.1])], "on the left")]
    table = cause_table(atts, 10)
    assert table[0]["n"] == 2 and table[0]["pct_of_rows"] == 20.0
    assert sum(r["n"] for r in table) == 3
    for origin, (component, phrase) in ORIGINS.items():
        assert component in ("parser", "representation", "executor") and phrase


def test_script_reports_one_cause_per_failure(tmp_path, monkeypatch):
    report = run_script(tmp_path, monkeypatch)
    att = report["attribution"]
    assert att["n_failures"] == report["n_failures"]
    assert sum(r["n"] for r in att["table"]) == report["n_failures"]
    assert sum(v["n"] for v in att["by_component"].values()) == report["n_failures"]
    assert att["rebuild_mismatches"] == 0
    causes = {(r["evidence"], r["origin"]) for r in att["table"]}
    assert ("no_program", "no_json") in causes
    assert ("class", "wrong_head") in causes or ("class", "synonym_not_label") in causes
    with open(tmp_path / "out" / "p" / "failures.csv", encoding="utf-8") as fh:
        assert all(row["cause"] for row in csv.DictReader(fh))
