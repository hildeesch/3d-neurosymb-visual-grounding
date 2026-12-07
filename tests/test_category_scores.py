"""Category evidence: logit scale and peak normalisation."""
import pytest
import torch

from grounding.representation import label_map
from grounding.representation import build
from grounding.resolution import resolver
from grounding.resolution.config import DEFAULT_RESOLVER


@pytest.fixture(autouse=True)
def raw_labels(monkeypatch):
    """These tests use raw labels; the ScanNet label map has its own tests."""
    monkeypatch.setattr(label_map, "LABEL_COLUMN", "raw")


COS = torch.tensor([0.95, 0.95, 0.90, 0.60])     # head word vs each object's label


class FakeCategory:
    """Stands in for the CLIP encoder: softmax(scale * cosine) over the objects."""

    def __init__(self):
        self.scales = []

    def forward(self, name, logit_scale=100.0):
        self.scales.append(logit_scale)
        return torch.softmax(logit_scale * COS, dim=0)


def test_default_scale_and_peak():
    enc = FakeCategory()
    out = build.category_scores(enc, "cabinet")
    assert enc.scales == [build.CATEGORY_LOGIT_SCALE] == [100.0]   # LaSP's scale
    assert torch.allclose(out[:2], torch.ones(2))
    assert torch.allclose(out[2], torch.exp(torch.tensor(100 * (0.90 - 0.95))))


def test_scale_softens_near_labels():
    enc = FakeCategory()
    at100 = build.category_scores(enc, "c", logit_scale=100.0)
    at50 = build.category_scores(enc, "c", logit_scale=50.0)
    assert at50[2] > at100[2]                    # a near label keeps more evidence
    lasp = build.category_scores(enc, "c", logit_scale=100.0, norm="sum")
    assert torch.allclose(lasp.sum(), torch.tensor(1.0))


def test_peak_norm_does_not_change_shipped_ranking():
    """Under z-score calibration a per-node constant scale cancels out."""
    g = torch.Generator().manual_seed(0)
    n, rel_num = 7, {"near": 1, "left": 1, "against wall": 0, "between": 2}
    labels = torch.tensor([0, 0, 0, 1, 1, 2, 2])
    for trial in range(50):
        base = {"near": torch.rand(n, n, generator=g), "left": torch.rand(n, n, generator=g),
                "against wall": torch.rand(n, generator=g),
                "between": torch.rand(n, n, n, generator=g)}
        cats = {name: torch.softmax(30 * ((labels == k).float()
                                          + 0.1 * torch.rand(n, generator=g)), 0)
                for k, name in enumerate(("chair", "table", "lamp"))}
        program = {"category": "chair", "relations": [
            {"relation_name": "near", "objects": [{"category": "table", "relations": [
                {"relation_name": "against wall", "objects": []}]}]},
            {"relation_name": "left", "objects": [{"category": "lamp", "relations": []}]},
            {"relation_name": "between", "objects": [{"category": "table", "relations": []},
                                                     {"category": "lamp", "relations": []}]}]}
        scores = []
        for norm in ("sum", "peak"):
            feats = dict(base)
            for name, v in cats.items():
                feats[name] = v if norm == "sum" else v / v.max()
            s = resolver.parse("", program, feats, torch.arange(n), rel_num=rel_num,
                               valid_relations=rel_num.keys(), config=DEFAULT_RESOLVER)
            scores.append(int(torch.argmax(s)))
        assert scores[0] == scores[1], trial


def test_executor_scale_equals_features_built_at_that_scale():
    """Re-scoring peak-normalised scale-100 features at s = building them at s."""
    from grounding.resolution.config import temper_category
    enc = FakeCategory()
    at100 = build.category_scores(enc, "c", logit_scale=100.0)
    for s in (50.0, 25.0, 150.0):
        built = build.category_scores(enc, "c", logit_scale=s)
        assert torch.allclose(temper_category(at100, s), built, rtol=1e-4, atol=1e-6), s
    assert temper_category(at100, 100.0) is at100
    lasp = build.category_scores(enc, "c", logit_scale=100.0, norm="sum")
    assert temper_category(lasp, 100.0) is lasp            # LaSP's own scores untouched


def test_resolver_applies_the_executor_scale_to_heads_and_anchors():
    n, rel_num = 4, {"near": 1}
    enc = FakeCategory()
    feats = {"chair": build.category_scores(enc, "chair", logit_scale=100.0),
             "table": torch.tensor([1e-9, 1e-9, 1.0, 1e-9]),
             "near": torch.full((n, n), 0.5).fill_diagonal_(0)}
    program = {"category": "chair", "relations": []}
    s50 = resolver.parse("", program, feats, torch.arange(n), rel_num=rel_num,
                         valid_relations=rel_num.keys(),
                         config=DEFAULT_RESOLVER.updated(category_scale=50.0))
    built = build.category_scores(enc, "chair", logit_scale=50.0)
    assert torch.allclose(s50, built, rtol=1e-4, atol=1e-6)


def test_extended_features_built_under_other_category_settings_are_stale(tmp_path, monkeypatch):
    import json
    from experiments.ablation import cli as C
    from grounding.resolution.artifacts import sha256
    tensor, parses = tmp_path / "f.pth", tmp_path / "p.jsonl"
    tensor.write_bytes(b"x")
    parses.write_text("{}\n")
    monkeypatch.setattr(C, "feature_tensor", lambda tree, split: tensor)
    meta = {"parses": {"sha256": sha256(parses)}, "tensor": {"sha256": sha256(tensor)}}
    (tmp_path / "f.pth.meta.json").write_text(json.dumps(meta))
    assert C.features_built_from("baseline", "test", parses)     # LaSP's: no setting
    assert not C.features_built_from("extended", "test", parses)  # unrecorded: rebuild
    meta["category"] = dict(build.category_settings(), logit_scale=50.0)
    (tmp_path / "f.pth.meta.json").write_text(json.dumps(meta))
    assert not C.features_built_from("extended", "test", parses)  # the old scale 50
    meta["category"] = build.category_settings()
    (tmp_path / "f.pth.meta.json").write_text(json.dumps(meta))
    assert C.features_built_from("extended", "test", parses)
