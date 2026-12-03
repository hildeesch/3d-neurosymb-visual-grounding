#!/usr/bin/env python3
"""Token usage per query of a parses file, recounted offline.

Every parser call sends the same system prompt plus one user turn and receives
one program, so the tokens a query costs follow from the parses file alone:

    input   the rendered prompt, exactly as parse_split.py rendered it (the
            ``sft`` ChatML layout for students, the model's chat template with
            thinking off for teachers), tokenized by the model's tokenizer
    output  the stored generation (``raw``), tokenized, plus the end-of-turn
            token unless the generation hit ``max_tokens`` (then it was cut)

The tokenizer and layout come from the parses file's ``.meta.json``. A GGUF
served by llama.cpp shares its Hugging Face tokenizer's vocabulary, so the
counts hold for the llama.cpp teachers too. GPT-4o (OpenAI) parses are counted
with tiktoken's o200k_base when it is installed, plus OpenAI's chat framing
(3 tokens per message and 3 for the reply), which is an estimate of what the
API meters; the paper's GPT-4o row comes from the LaSP paper anyway.

    python -m experiments.efficiency.count_tokens --arms all
    python -m experiments.efficiency.count_tokens --parses data/parses/test/<file>.jsonl

Writes ``<parses>.tokens.json`` next to each parses file (and a copy under
artifacts/results/efficiency/tokens/), with per-query mean, median, sd, p90 and
totals.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from grounding.parsing.generation import chat_text, template_prompt
from grounding.parsing.models import STUDENTS, TEACHERS
from grounding.parsing.tree import DEFAULT_PROMPT, TREE_PROMPTS, user_turn
from grounding.paths import REPO_ROOT, RESULTS
from grounding.resolution.artifacts import sha256

OUT = RESULTS / "efficiency" / "tokens"
#: OpenAI chat framing: tokens per message, and the primed reply
_OPENAI_PER_MESSAGE, _OPENAI_REPLY = 3, 3


def describe(values: list[int]) -> dict:
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {"n": len(values), "mean": round(statistics.fmean(values), 2),
            "median": statistics.median(values),
            "sd": round(statistics.pstdev(values), 2),
            "p90": ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))],
            "min": ordered[0], "max": ordered[-1], "sum": int(sum(values))}


def tokenizer_for(meta: dict):
    """(kind, tokenizer name) for a parses file's model."""
    backend = meta.get("backend") or "hf"
    if backend == "openai":
        return "openai", meta.get("model") or "gpt-4o"
    if backend == "llamacpp":
        name = (meta.get("decoding") or {}).get("template_tokenizer")
        if not name and meta.get("teacher") in TEACHERS:
            name = TEACHERS[meta["teacher"]].tokenizer
        return "hf", name
    name = meta.get("model")
    if not name and meta.get("student") in STUDENTS:
        name = STUDENTS[meta["student"]].hf
    return "hf", name


def load_hf(name: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


class Counter_:
    """Counts input/output tokens for one parses file's model and layout."""

    def __init__(self, meta: dict, tokenizer=None, encoding=None):
        self.meta = meta
        self.kind, self.name = tokenizer_for(meta)
        self.system = TREE_PROMPTS[meta.get("prompt") or DEFAULT_PROMPT]
        self.style = meta.get("style") or ("rollout" if meta.get("teacher") else "sft")
        decoding = meta.get("decoding") or {}
        self.max_tokens = decoding.get("max_tokens") or (320 if meta.get("teacher") else 256)
        self.suffix = " /no_think" if decoding.get("no_think") else ""
        if self.kind == "openai":
            if encoding is None:
                try:
                    import tiktoken
                    encoding = tiktoken.get_encoding("o200k_base")
                except ImportError:
                    sys.exit("counting GPT-4o tokens needs tiktoken (pip install tiktoken)")
            self.encoding = encoding
            self.method = "tiktoken o200k_base + OpenAI chat framing (estimate)"
        else:
            if not self.name:
                sys.exit("the parses file's .meta.json names no model/tokenizer")
            self.tok = tokenizer if tokenizer is not None else load_hf(self.name)
            self.method = f"Hugging Face tokenizer {self.name}, {self.style} layout"

    def input_tokens(self, sentence: str) -> int:
        user = user_turn(sentence) + self.suffix
        if self.kind == "openai":
            return (len(self.encoding.encode(self.system)) + len(self.encoding.encode(user))
                    + 2 * _OPENAI_PER_MESSAGE + _OPENAI_REPLY)
        if self.style == "rollout":
            return len(template_prompt(self.tok, self.system, user, tokenize=True))
        return len(self.tok.encode(chat_text(self.system, user), add_special_tokens=False))

    def output_tokens(self, raw: str | None) -> tuple[int, bool]:
        text = (raw or "").split("<|im_end|>")[0]
        if self.kind == "openai":
            return len(self.encoding.encode(text)), False
        n = len(self.tok.encode(text, add_special_tokens=False))
        truncated = n >= self.max_tokens
        return (n if truncated else n + 1), truncated


def count_file(parses: Path, *, tokenizer=None, encoding=None, write=True) -> dict:
    meta_path = Path(str(parses) + ".meta.json")
    if not meta_path.exists():
        sys.exit(f"{parses} has no .meta.json: its model and layout are unknown")
    meta = json.loads(meta_path.read_text())
    counter = Counter_(meta, tokenizer=tokenizer, encoding=encoding)
    ins, outs, totals, truncated = [], [], [], 0
    for line in open(parses):
        if not line.strip():
            continue
        row = json.loads(line)
        i = counter.input_tokens(row.get("sentence") or row.get("utterance") or "")
        o, cut = counter.output_tokens(row.get("raw"))
        ins.append(i)
        outs.append(o)
        totals.append(i + o)
        truncated += cut
    rel = str(parses.relative_to(REPO_ROOT)) if parses.is_relative_to(REPO_ROOT) else str(parses)
    summary = {
        "producer": "experiments/efficiency/count_tokens.py",
        "parses": {"path": rel, "sha256": sha256(parses)},
        "model": meta.get("model"), "backend": meta.get("backend"),
        "teacher": meta.get("teacher"), "student": meta.get("student"),
        "adapter": meta.get("adapter"), "style": counter.style,
        "prompt": meta.get("prompt"), "method": counter.method,
        "max_tokens": counter.max_tokens, "truncated": truncated,
        "per_query": {"input": describe(ins), "output": describe(outs),
                      "total": describe(totals)},
    }
    if write:
        Path(str(parses) + ".tokens.json").write_text(json.dumps(summary, indent=2) + "\n")
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{parses.stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def arm_files(names, constrained=True) -> dict[str, Path]:
    from experiments.ablation import design as D
    names = list(D.PARSERS) if names == ["all"] else names
    return {n: REPO_ROOT / D.parses_for(n, constrained) for n in names}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parses", type=Path, action="append", default=[])
    ap.add_argument("--arms", nargs="+", default=None,
                    help="ablation parser arms (or 'all'): their default test parses")
    ap.add_argument("--no-grammar", action="store_true",
                    help="with --arms: the parses decoded without the grammar")
    args = ap.parse_args(argv)
    files = {str(p): (p if p.is_absolute() else REPO_ROOT / p) for p in args.parses}
    if args.arms:
        files.update(arm_files(args.arms, not args.no_grammar))
    if not files:
        ap.error("pass --parses or --arms")
    print(f"{'parses':<62}{'input':>8}{'output':>8}{'total':>8}  (mean tokens per query)")
    for name, path in files.items():
        if not path.exists():
            print(f"{name:<62}  missing: {path}")
            continue
        s = count_file(path)
        q = s["per_query"]
        print(f"{path.name[:60]:<62}{q['input']['mean']:>8}{q['output']['mean']:>8}"
              f"{q['total']['mean']:>8}" + (f"  ({s['truncated']} cut at max_tokens)"
                                            if s["truncated"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
