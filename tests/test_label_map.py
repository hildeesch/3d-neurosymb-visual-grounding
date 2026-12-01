"""ScanNet label map: loading, both-sided mapping, and switching it off."""
import pytest
import torch

from grounding.representation import build, label_map

HEADER = ("id\traw_category\tcategory\tcount\tnyu40id\teigen13id\tnyuClass\t"
          "nyu40class\teigen13class\n")
ROWS = [("1", "books", "book", "100", "23", "7", "books", "books", "Books"),
        ("2", "book", "book", "50", "23", "7", "books", "books", "Books"),
        ("3", "kitchen cabinets", "kitchen cabinet", "40", "3", "6", "cabinet",
         "cabinet", "Furniture"),
        ("4", "file cabinet", "file cabinet", "30", "3", "6", "cabinet", "cabinet",
         "Furniture"),
        ("5", "doors", "door", "20", "8", "12", "door", "door", "Wall")]


@pytest.fixture
def table(tmp_path, monkeypatch):
    path = tmp_path / "scannetv2-labels.combined.tsv"
    path.write_text(HEADER + "".join("\t".join(r) + "\n" for r in ROWS))
    monkeypatch.setattr(label_map, "SCANNET_LABEL_MAP", path)
    monkeypatch.setattr(label_map, "LABEL_COLUMN", "category")
    label_map._load.cache_clear()
    yield path
    label_map._load.cache_clear()


def test_category_column_singularises(table):
    assert label_map.map_label("Books") == "book"
    assert label_map.map_label("kitchen  cabinets") == "kitchen cabinet"
    assert label_map.map_label("lamp") == "lamp"            # unlisted: passes through
    assert label_map.map_labels(["book", "books", "doors"]) == ["book", "book", "door"]


def test_other_column_and_raw(table):
    assert label_map.map_label("kitchen cabinets", "nyu40class") == "cabinet"
    assert label_map.map_label("Books", "raw") == "Books"


def test_scene_copy_not_mutated(table):
    scene = {"inst_labels": ["books", "table"], "obj_ids": [3, 4]}
    out = label_map.with_mapped_labels(scene)
    assert out["inst_labels"] == ["book", "table"]
    assert scene["inst_labels"] == ["books", "table"] and out["obj_ids"] is scene["obj_ids"]


def test_head_is_mapped_too(table):
    seen = []

    class Fake:
        def forward(self, name, logit_scale=100.0):
            seen.append(name)
            return torch.tensor([0.5, 0.25, 0.25])
    build.category_scores(Fake(), "books")
    assert seen == ["book"]


def test_missing_file_and_column(tmp_path, monkeypatch):
    label_map._load.cache_clear()
    monkeypatch.setattr(label_map, "SCANNET_LABEL_MAP", tmp_path / "absent.tsv")
    monkeypatch.setattr(label_map, "LABEL_COLUMN", "category")
    with pytest.raises(FileNotFoundError, match="GROUNDING_CATEGORY_LABELS=raw"):
        label_map.map_label("books")
    bad = tmp_path / "bad.tsv"
    bad.write_text("raw_category\tother\nbooks\tbook\n")
    monkeypatch.setattr(label_map, "SCANNET_LABEL_MAP", bad)
    with pytest.raises(ValueError, match="'category'"):
        label_map.map_label("books")
    label_map._load.cache_clear()
