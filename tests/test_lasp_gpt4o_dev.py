"""GPT-4o with LaSP's prompt on dev: prompt filling, program extraction, rows."""
import json

from experiments.parser_adaptation import lasp_gpt4o_dev as L
from grounding.parsing import openai_backend


def test_program_is_the_last_object_with_a_category():
    reply = ('Plan: the target is a chair {not json}. First {"a": 1}.\n'
             '```json\n{"category": "chair", "relations": [{"relation_name": "near", '
             '"objects": [{"category": "desk {left}", "relations": []}]}]}\n```')
    prog = L.program_of(reply)
    assert prog["category"] == "chair"
    assert prog["relations"][0]["objects"][0]["category"] == "desk {left}"
    assert L.program_of("no program here") is None


def test_messages_keep_the_prompt_braces():
    prompt = 'Output JSON like {"category": ...}.\nUtterance: {utterance}'
    system, user = L.messages_for(prompt, None, "{utterance}", "the red chair")
    assert system == "" and user.endswith("Utterance: the red chair")
    assert '{"category": ...}' in user
    system, user = L.messages_for("You parse.", None, "{utterance}", "the red chair")
    assert (system, user) == ("You parse.", "the red chair")


def test_run_writes_rows_usage_and_resumes(tmp_path, monkeypatch):
    rows = tmp_path / "dev.jsonl"
    rows.write_text("".join(json.dumps({"row_idx": i * 7, "scan_id": "scene0000_00",
                                        "target_id": i, "utterance": f"chair {i}"}) + "\n"
                            for i in range(3)))
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Parse: {utterance}")
    calls = []

    class FakeChat:
        def __init__(self, model, workers=4):
            pass

        def sample(self, system, user, **kw):
            calls.append(user)
            text = "plan..." if user.endswith("2") else '{"category": "chair", "relations": []}'
            return openai_backend.ChatResult([text], "fp", ["stop"],
                                             {"prompt_tokens": 100, "completion_tokens": 20,
                                              "total_tokens": 120})
    monkeypatch.setattr(openai_backend, "OpenAIChat", FakeChat)
    out = tmp_path / "out.jsonl"
    args = ["--prompt", str(prompt), "--rows", str(rows), "--out", str(out), "--workers", "1"]
    assert L.main(args) == 0
    got = [json.loads(l) for l in open(out)]
    assert [g["row_idx"] for g in got] == [0, 7, 14]
    assert got[0]["json_obj"] == {"category": "chair", "relations": []}
    assert got[2]["json_obj"] is None and got[2]["raw"] == "plan..."
    meta = json.loads(open(str(out) + ".meta.json").read())
    assert meta["tokens_per_query"]["mean"] == 120 and meta["without_program"] == 1
    assert meta["model"] == "gpt-4o-2024-08-06" and meta["prompt"]["placeholder_found"]
    assert L.main(args) == 0 and len(calls) == 3          # resumed: nothing re-sent
