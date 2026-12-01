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
    assert enc.scales == [build.CATEGORY_LOGIT_SCALE] == [50.0]
    assert torch.allclose(out[:2], torch.ones(2))
    assert torch.allclose(out[2], torch.exp(torch.tensor(50 * (0.90 - 0.95))))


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
