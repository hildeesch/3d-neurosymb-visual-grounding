"""Importing LaSP's released GPT-4o parses as a parser arm."""
import csv
import json

import pytest

from experiments.parser_adaptation import import_lasp_parses as I


def corpus(tmp_path):
    path = tmp_path / "nr3d_test.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["scan_id", "target_id", "utterance"])
        w.writeheader()
        for i in range(5):
            w.writerow({"scan_id": f"scene{i:04d}_00", "target_id": i,
                        "utterance": f"the chair number {i}"})
    return path


def test_rows_match_by_index_or_text_and_keep_programs(tmp_path, monkeypatch):
    monkeypatch.setattr(I, "sha256", lambda _p: "x")
    prog = {"category": "chair", "relations": [{"relation_name": "next to",
                                                "objects": [{"category": "table",
                                                             "relations": []}]}]}
    rows = [
        {"dataset_idx": 0, "scan_id": "scene0000_00", "target_id": 0, "json_obj": prog},
        # wrong index, right text: matched by scene, target and utterance
        {"dataset_idx": 3, "scan_id": "scene0001_00", "target_id": 1,
         "utterance": "The chair  number 1", "json_obj": json.dumps(prog)},
        {"dataset_idx": 2, "scan_id": "scene0002_00", "target_id": 2, "json_obj": None},
    ]
    src = tmp_path / "nr3d.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "out.jsonl"
    assert I.main(["--source", str(src), "--corpus", str(corpus(tmp_path)),
                   "--out", str(out)]) == 0
    got = [json.loads(l) for l in open(out)]
    # every test expression, the ones LaSP has no program for as failures
    assert [r["row_idx"] for r in got] == [0, 1, 2, 3, 4]
    assert got[0]["json_obj"] == prog and got[1]["json_obj"] == prog   # parsed from str
    assert got[2]["json_obj"] is None and got[1]["sentence"] == "the chair number 1"
    assert got[3]["json_obj"] is None and got[3]["source"] == "lasp_gpt4o:missing"
    meta = json.loads(open(str(out) + ".meta.json").read())
    assert meta["matching"]["by_index"] == 2 and meta["matching"]["by_text"] == 1
    assert meta["matching"]["test_rows_without_lasp_parse"] == 2
    assert meta["model"] == "gpt-4o-2024-08-06"


def test_refuses_a_file_that_is_not_the_test_set(tmp_path):
    src = tmp_path / "nr3d.jsonl"
    src.write_text("".join(json.dumps({"scan_id": "x", "target_id": 9, "utterance": "?",
                                       "json_obj": {}}) + "\n" for _ in range(10)))
    with pytest.raises(SystemExit):
        I.main(["--source", str(src), "--corpus", str(corpus(tmp_path)),
                "--out", str(tmp_path / "o.jsonl")])
