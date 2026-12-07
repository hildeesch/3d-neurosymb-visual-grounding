"""Per-relation normalisation overrides and the exhaustive mapping search."""
import json
import random
from collections import Counter

import numpy as np
import pytest
import torch

from grounding.resolution import resolver
from grounding.resolution.config import (DEFAULT_RESOLVER, ResolverConfig,
                                         load_norm_overrides, resolver_metadata)

N = 6
REL_NUM = {"near": 1, "above": 1, "left": 1, "against wall": 0, "larger": 0,
           "between": 2}


def scene(seed=0):
    g = torch.Generator().manual_seed(seed)
    labels = torch.tensor([0, 0, 0, 1, 1, 2])
    def category(k):
        return torch.softmax(100 * (labels == k).float(), dim=0)
    concepts = {"chair": category(0), "table": category(1), "lamp": category(2),
                "against wall": torch.rand(N, generator=g),
                "larger": torch.rand(N, generator=g),
                "between": torch.rand(N, N, N, generator=g)}
    for name in ("near", "above", "left"):
        m = torch.rand(N, N, generator=g)
        m.fill_diagonal_(0)
        concepts[name] = m
    return concepts, torch.arange(N)


def rel(name, *anchors, rank=None, negative=False):
    return {"relation_name": name, "objects": list(anchors), "rank": rank,
            "negative": negative}


def node(category, *relations):
    return {"category": category, "relations": list(relations)}


def run(program, config, seed=0):
    concepts, valid = scene(seed)
    return resolver.parse("", program, concepts, valid, rel_num=REL_NUM,
                          valid_relations=REL_NUM.keys(), config=config)


PROGRAM = node("chair", rel("near", node("table", rel("against wall"))),
               rel("left", node("lamp"), rank=1), rel("larger"))


def test_no_overrides_is_the_shipped_resolver():
    assert DEFAULT_RESOLVER.norm_overrides == ()
    same = DEFAULT_RESOLVER.updated(norm_overrides={"near": "zscore_sigmoid"})
    assert torch.equal(run(PROGRAM, DEFAULT_RESOLVER), run(PROGRAM, same))


def test_uniform_overrides_equal_the_global_mode():
    every = {k: "zscore" for k in REL_NUM}
    a = run(PROGRAM, DEFAULT_RESOLVER.updated(norm_overrides=every))
    b = run(PROGRAM, DEFAULT_RESOLVER.updated(norm_mode="zscore"))
    assert torch.allclose(a, b)


def test_override_touches_only_its_relation():
    base = run(PROGRAM, DEFAULT_RESOLVER)
    near = run(PROGRAM, DEFAULT_RESOLVER.updated(norm_overrides={"near": "zscore"}))
    unused = run(PROGRAM, DEFAULT_RESOLVER.updated(norm_overrides={"above": "zscore"}))
    assert not torch.allclose(base, near)
    assert torch.equal(base, unused)
    # the anchor's relation is a relation too: its own key reaches it
    wall = run(PROGRAM, DEFAULT_RESOLVER.updated(norm_overrides={"against wall": "zscore"}))
    assert not torch.allclose(base, wall)


def test_ranked_key_reaches_rank_one_only_as_ranked():
    base = run(PROGRAM, DEFAULT_RESOLVER)
    ranked = run(PROGRAM, DEFAULT_RESOLVER.updated(norm_overrides={"left|ranked": "zscore"}))
    plain = run(node("chair", rel("left", node("lamp"))),
                DEFAULT_RESOLVER.updated(norm_overrides={"left|ranked": "zscore"}))
    assert not torch.allclose(base, ranked)
    assert torch.equal(plain, run(node("chair", rel("left", node("lamp"))), DEFAULT_RESOLVER))
    cfg = DEFAULT_RESOLVER.updated(norm_overrides={"left|ranked": "zscore", "left": "softmax"})
    assert cfg.norm_for("left", ranked=True) == "zscore"
    assert cfg.norm_for("left") == "softmax"
    assert cfg.norm_for("near") == DEFAULT_RESOLVER.norm_mode


def test_overrides_are_hashable_validated_and_recorded(tmp_path):
    a = ResolverConfig(norm_overrides={"near": "zscore", "far": "zscore"})
    b = ResolverConfig(norm_overrides=(("far", "zscore"), ("near", "zscore")))
    assert a == b and hash(a) == hash(b)
    with pytest.raises(ValueError):
        ResolverConfig(norm_overrides={"near": "tanh"})
    assert resolver_metadata(a)["norm_overrides"] == {"far": "zscore", "near": "zscore"}
    f = tmp_path / "sel.json"
    f.write_text(json.dumps({"norm_overrides": {"near": "zscore"}, "other": 1}))
    assert load_norm_overrides(str(f)) == (("near", "zscore"),)
    assert load_norm_overrides('{"left": "zscore"}') == (("left", "zscore"),)
    assert load_norm_overrides(None) == ()


# --- mapping search ----------------------------------------------------------

def programs():
    rng = random.Random(3)
    names = ["near", "above", "left", "against wall", "larger"]
    out = []
    for i in range(24):
        rels = []
        for name in rng.sample(names, rng.randint(1, 3)):
            if REL_NUM[name] == 1:
                rels.append(rel(name, node(rng.choice(["table", "lamp"])),
                                rank=rng.choice([None, None, 1])))
            else:
                rels.append(rel(name))
        out.append(node("chair", *rels))
    return out


@pytest.fixture
def synthetic(monkeypatch):
    from experiments.executor import mapping_search as M
    from experiments.executor import runner as R

    progs = programs()
    rows = [{"row_idx": i, "scan_id": f"s{i % 3}", "target_id": 10 + (i % 3),
             "json_obj": p} for i, p in enumerate(progs)]
    rows.append({"row_idx": 99, "scan_id": "s0", "target_id": 10, "json_obj": None})

    def scene_rows(rs, _programs_of, **_kw):
        for r in rs:
            concepts, valid = scene(int(r["scan_id"][1:]))
            yield r, concepts, valid, [10 + i for i in range(N)]

    def default_score(config, representation="extended"):
        def score(program, concepts, valid):
            return resolver.parse("", program, concepts, valid, rel_num=REL_NUM,
                                  valid_relations=REL_NUM.keys(), config=config)
        return score

    monkeypatch.setattr(R, "scene_rows", scene_rows)
    monkeypatch.setattr(R, "default_score", default_score)
    return M, R, rows, default_score, scene_rows


def direct_correct(rows, config, default_score, scene_rows):
    from experiments.executor import runner as R
    score = default_score(config)
    total = 0
    for r, concepts, valid, ids in scene_rows([r for r in rows if r["json_obj"]], None):
        total += R.correct_under(score, r["json_obj"], concepts, valid, ids, r["target_id"])
    return total


@pytest.mark.parametrize("mode", ["name", "ranked"])
def test_tables_reproduce_every_global_mapping_exactly(synthetic, mode):
    M, R, rows, default_score, scene_rows = synthetic
    tables, lasp = M.row_tables(rows, mode, Counter())
    keys = sorted({k for ks, _ in tables.values() for k in ks})
    acc = M.global_accuracy(tables, keys)
    rng = random.Random(0)
    for g in [0, 2 ** len(keys) - 1, *rng.sample(range(2 ** len(keys)), 6)]:
        assign = M.decode(g, keys)
        cfg = M.config_for(assign)
        assert acc[g] == direct_correct(rows, cfg, default_score, scene_rows), assign
    assert tables[99][0] == () and not tables[99][1].any()
    assert set(lasp) == {r["row_idx"] for r in rows}


def test_best_prefers_fewest_softmax_and_cv_is_consistent(synthetic):
    M, R, rows, *_ = synthetic
    acc = np.array([5, 7, 7, 6])           # g=1 and g=2 tie, both one softmax
    assert M.best_assignment(acc) == (1, 2)
    acc = np.array([7, 7, 7, 7])
    assert M.best_assignment(acc) == (0, 4)
    tables, _ = M.row_tables(rows, "name", Counter())
    keys = sorted({k for ks, _ in tables.values() for k in ks})
    folds = M.folds_by_scene(rows, 3, 0)
    assert all(folds[r["row_idx"]] == folds[rows[0]["row_idx"]]
               for r in rows if r["scan_id"] == rows[0]["scan_id"])
    held, per_fold = M.cross_validate({100.0: tables}, keys, folds, 3)
    full = M.global_accuracy(tables, keys)
    assert held["all_sigmoid"] == full[0] == held["all_sigmoid@100"]
    assert held["all_softmax"] == full[-1]
    assert len(per_fold) == 3


def test_scale_selection_prefers_the_first_scale_on_ties():
    from experiments.executor import mapping_search as M
    a100, a50 = np.array([5, 7, 6, 7]), np.array([7, 6, 7, 7])
    assert M.best_over_scales({100.0: a100, 50.0: a50}) == (100.0, 1, 5)
    assert M.best_over_scales({100.0: a100, 50.0: a50 + 1}) == (50.0, 0, 3)
    sel = {"norm_overrides": {"near": "zscore"}, "category_scale": 50.0,
           "per_scale": {"100": {"category_scale": 100.0, "norm_overrides": {}},
                         "50": {"category_scale": 50.0,
                                "norm_overrides": {"near": "zscore"}}}}
    c = M.confirm_configs(sel)
    assert set(c) == {"lasp_raw_softmax", "all_softmax", "all_sigmoid", "best",
                      "all_softmax@50", "all_sigmoid@50", "best@50", "selected"}
    assert c["selected"].category_scale == 50.0 == c["best@50"].category_scale
    assert c["all_sigmoid"].category_scale == 100.0
    # an older selection file (no scales) still confirms at 100
    old = M.confirm_configs({"norm_overrides": {}})
    assert set(old) == {"lasp_raw_softmax", "all_softmax", "all_sigmoid", "best",
                        "selected"}


def test_search_and_confirm_write_reports(synthetic, tmp_path, monkeypatch):
    M, R, rows, *_ = synthetic
    monkeypatch.setattr(R, "load_all_rows", lambda _p: rows)
    monkeypatch.setattr(M, "sha256", lambda _p: "x")
    monkeypatch.setattr(R, "strata", lambda rs, split: {r["row_idx"]: (False, False)
                                                        for r in rs})
    monkeypatch.setattr(M, "guard_split", lambda *a: None)

    def evaluate_arms(rs, arms, **_kw):
        out = {}
        for arm, score in arms.items():
            out[arm] = {r["row_idx"]: False for r in rs}
            for r, concepts, valid, ids in R.scene_rows([r for r in rs if r["json_obj"]], None):
                out[arm][r["row_idx"]] = R.correct_under(score, r["json_obj"], concepts,
                                                         valid, ids, r["target_id"])
        return out
    monkeypatch.setattr(R, "evaluate_arms", evaluate_arms)
    assert M.main(["search", "--parses", "data/parses/dev/x.jsonl", "--out",
                   str(tmp_path), "--folds", "3"]) == 0
    sel = json.loads((tmp_path / "selection.json").read_text())
    report = json.loads((tmp_path / "search_x.json").read_text())
    assert report["n_rows"] == len(rows)
    assert report["dev"]["selected_pp"] >= max(report["dev"]["all_sigmoid_pp"],
                                               report["dev"]["all_softmax_pp"])
    assert set(sel["norm_overrides"].values()) <= {"zscore"}
    assert M.main(["confirm", "--parses", "data/parses/test/x.jsonl", "--selection",
                   str(tmp_path / "selection.json"), "--out", str(tmp_path),
                   "--confirm-on-test", "--n-boot", "200"]) == 0
    conf = json.loads((tmp_path / "confirm_x.json").read_text())
    assert set(conf["arms"]) == {"lasp_raw_softmax", "all_softmax", "all_sigmoid",
                                 "best", "all_softmax@50", "all_sigmoid@50", "best@50",
                                 "selected"}
    assert sel["category_scale"] in (100.0, 50.0) and set(sel["per_scale"]) == {"100", "50"}
    assert set(report["per_scale"]) == {"100", "50"}
    sel_pp = conf["arms"]["selected"]["accuracy"]["overall"]["accuracy_pp"]
    assert sel_pp == report["dev"]["selected_pp"]     # same rows here
    for key, ps in report["per_scale"].items():       # each scale's best, same rows
        arm = "best" if key == "100" else f"best@{key}"
        assert conf["arms"][arm]["accuracy"]["overall"]["accuracy_pp"] == ps["best_pp"]
