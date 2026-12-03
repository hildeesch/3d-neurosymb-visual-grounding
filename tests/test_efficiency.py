"""Token recounting and the grounding-time harness, with stand-in models."""
import json

import pytest

from experiments.efficiency import count_tokens as C
from experiments.efficiency import grounding_time as G
from grounding.parsing.generation import chat_text
from grounding.parsing.tree import TREE_PROMPTS, user_turn


class WordTok:
    """Splits on spaces; the chat template adds a fixed 4-token frame."""

    def encode(self, text, add_special_tokens=False):
        return text.split()

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True,
                            enable_thinking=False):
        words = ["<s>", "<t>", "<u>", "<a>"] + [w for m in messages
                                                for w in m["content"].split()]
        return words if tokenize else " ".join(words)


def write(tmp_path, meta, rows):
    p = tmp_path / "nr3d_test_x.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "nr3d_test_x.jsonl.meta.json").write_text(json.dumps(meta))
    return p


def test_student_and_teacher_layouts(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "OUT", tmp_path / "out")
    sentence = "the chair by the door"
    raw = '{"category": "chair"}'
    rows = [{"sentence": sentence, "raw": raw}, {"sentence": sentence, "raw": None}]
    system = TREE_PROMPTS["tree_v1"]
    sft_in = len(chat_text(system, user_turn(sentence)).split())

    p = write(tmp_path, {"backend": "hf", "model": "m", "style": "sft", "prompt": "tree_v1",
                         "decoding": {"max_tokens": 256}}, rows)
    s = C.count_file(p, tokenizer=WordTok())
    q = s["per_query"]
    assert q["input"]["mean"] == sft_in
    assert q["output"]["max"] == len(raw.split()) + 1          # + end-of-turn
    assert q["output"]["min"] == 1
    assert q["total"]["sum"] == 2 * sft_in + len(raw.split()) + 2
    assert json.loads((tmp_path / "nr3d_test_x.jsonl.tokens.json").read_text())["method"]

    p = write(tmp_path, {"backend": "llamacpp", "teacher": "qwen", "style": "rollout",
                         "prompt": "tree_v1",
                         "decoding": {"max_tokens": 2, "template_tokenizer": "x"}}, rows)
    s = C.count_file(p, tokenizer=WordTok())
    assert s["per_query"]["input"]["mean"] == 4 + len(system.split()) + \
        len(user_turn(sentence).split())
    # 2 words >= max_tokens 2: cut, so no end-of-turn token
    assert s["truncated"] == 1 and s["per_query"]["output"]["max"] == len(raw.split())


def test_openai_estimate(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "OUT", tmp_path / "out")
    enc = type("E", (), {"encode": staticmethod(lambda t: t.split())})()
    p = write(tmp_path, {"backend": "openai", "model": "gpt-4o-2024-08-06",
                         "style": "rollout", "prompt": "tree_v1"},
              [{"sentence": "a b", "raw": "x y"}])
    s = C.count_file(p, encoding=enc)
    assert s["per_query"]["output"]["mean"] == 2
    assert "estimate" in s["method"]


def test_describe_and_draw():
    d = G.describe([1, 2, 3, 4])
    assert d["mean"] == 2.5 and d["median"] == 2.5 and d["n"] == 4
    rows = [{"row_idx": i} for i in range(50)]
    sample, warm = G.draw(rows, 10, 3, 0)
    assert len(sample) == 10 and len(warm) == 3
    assert not {r["row_idx"] for r in sample} & {r["row_idx"] for r in warm}
    assert G.draw(rows, 10, 3, 0) == (sample, warm)


def test_time_query_records_stages():
    class P(G.Parser):
        def __call__(self, sentence):
            return '{"category": "chair", "color": null, "relations": []}', 100, 12

    def grounder(scan_id, program, target_id):
        assert program == {"category": "chair", "relations": []}
        return 0.01, 0.002, True

    rec = G.time_query({"row_idx": 1, "scan_id": "s", "target_id": 3, "sentence": "x"},
                       P(), grounder)
    assert rec["outcome"] == "ok" and rec["correct"] is True and rec["tokens"] == 112
    assert rec["grounding_s"] == pytest.approx(0.012)
    assert rec["total_s"] == pytest.approx(rec["parse_s"] + 0.012)

    class Bad(G.Parser):
        def __call__(self, sentence):
            return "not json", 100, 5
    rec = G.time_query({"row_idx": 2, "scan_id": "s", "target_id": 3, "sentence": "x"},
                       Bad(), grounder)
    assert rec["outcome"] == "no_json" and rec["features_s"] is None
    s = G.summarise([rec])
    assert s["executable"] == 0 and s["total_s"]["n"] == 1
