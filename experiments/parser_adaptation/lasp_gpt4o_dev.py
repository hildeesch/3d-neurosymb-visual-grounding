#!/usr/bin/env python3
"""GPT-4o with LaSP's parsing prompt on the dev rows: LaSP's parser, on dev.

LaSP released its GPT-4o programs for the Nr3D test set only
(``import_lasp_parses.py``). The baseline's dev numbers (e.g. its failure
causes before any intervention) need the same parser on the dev rows, so this
runs GPT-4o (``gpt-4o-2024-08-06``, the snapshot LaSP reports) with LaSP's own
prompt, taken from a LaSP checkout -- nothing here rewrites it.

Prompt: ``--prompt`` is LaSP's prompt file. If it contains the placeholder
(``--placeholder``, default ``{utterance}``), the utterance is substituted
there and the whole text is sent as the user message (with ``--system`` as
the system message, if given). Otherwise the file is the system message and
the utterance is the user message. Plain substitution, not str.format, so the
JSON braces in the prompt are left alone.

Output: LaSP writes a plan before the program, so the program is the LAST
JSON object in the reply that has a ``category`` key (code fences ignored).
A reply without one keeps ``json_obj: null`` (scored as a failure, cause C1).
Rows are written in the parses format (``row_idx``, ``scan_id``,
``target_id``, ``sentence``, ``json_obj``) plus the raw reply and the API's
token usage, so tokens per query are measured, not assumed. Resumable.

    python -m experiments.parser_adaptation.lasp_gpt4o_dev \\
        --prompt <LaSP checkout>/<its parsing prompt> --limit 20   # check first
    python -m experiments.parser_adaptation.lasp_gpt4o_dev --prompt ...
    python -m experiments.error_analysis.categorise \\
        --parses data/parses/dev/nr3d_dev_lasp_gpt4o.jsonl \\
        --representation lasp --executor lasp
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

from grounding.paths import CORPORA, REPO_ROOT
from grounding.resolution.artifacts import git_commit, sha256

ROWS = CORPORA / "nr3d_dev.jsonl"
OUT = Path("data/parses/dev/nr3d_dev_lasp_gpt4o.jsonl")
MODEL = "gpt-4o-2024-08-06"
_FENCE = re.compile(r"```(?:json)?")


def json_objects(text: str) -> list:
    """Every balanced top-level ``{...}`` in ``text`` that parses as JSON."""
    text = _FENCE.sub("", text or "")
    found, depth, start, in_str, esc = [], 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"' and depth:
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                try:
                    found.append(json.loads(text[start:i + 1]))
                except json.JSONDecodeError:
                    pass
    return found


def program_of(reply: str):
    """The last JSON object with a ``category`` key, else None."""
    for obj in reversed(json_objects(reply)):
        if isinstance(obj, dict) and "category" in obj:
            return obj
    return None


def messages_for(prompt: str, system: str | None, placeholder: str, sentence: str):
    """(system, user) for one utterance; see the module docstring."""
    if placeholder in prompt:
        return system or "", prompt.replace(placeholder, sentence)
    return prompt, sentence


def load_rows(path: Path, limit: int = 0) -> list[dict]:
    rows = []
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            rows.append({"row_idx": r["row_idx"], "scan_id": r["scan_id"],
                         "target_id": int(r["target_id"]),
                         "sentence": r.get("sentence") or r["utterance"]})
    return rows[:limit] if limit else rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", type=Path, required=True, help="LaSP's parsing prompt file")
    ap.add_argument("--system", type=Path, default=None,
                    help="system message file, when --prompt holds the placeholder")
    ap.add_argument("--placeholder", default="{utterance}")
    ap.add_argument("--rows", type=Path, default=ROWS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1024,
                    help="room for LaSP's plan before the program")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="first N rows only (a check)")
    args = ap.parse_args(argv)

    def under_root(p: Path) -> Path:
        return p if p.is_absolute() else REPO_ROOT / p

    prompt = args.prompt.read_text()
    system = args.system.read_text() if args.system else None
    rows = load_rows(under_root(args.rows), args.limit)
    out = under_root(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta_path = Path(str(out) + ".meta.json")
    meta = {"producer": "experiments/parser_adaptation/lasp_gpt4o_dev.py",
            "git_commit": git_commit(), "command": " ".join(sys.argv),
            "rows": {"path": str(args.rows), "sha256": sha256(under_root(args.rows))},
            "prompt": {"path": str(args.prompt), "sha256": sha256(args.prompt),
                       "placeholder": args.placeholder,
                       "placeholder_found": args.placeholder in prompt},
            "system": ({"path": str(args.system), "sha256": sha256(args.system)}
                       if args.system else None),
            "model": args.model, "backend": "openai", "style": "lasp", "teacher": "lasp",
            "decoding": {"temperature": args.temperature, "max_tokens": args.max_tokens,
                         "seed": args.seed},
            "extraction": "last JSON object with a 'category' key"}
    done = set()
    if out.exists():
        if meta_path.exists():
            old = json.loads(meta_path.read_text())
            for key in ("prompt", "system", "model", "decoding"):
                if old.get(key) != meta.get(key):
                    sys.exit(f"{out} was made with another {key}; pass a new --out")
        done = {json.loads(l)["row_idx"] for l in open(out) if l.strip()}
    todo = [r for r in rows if r["row_idx"] not in done]
    print(f"{len(rows)} dev rows, {len(done)} done, {len(todo)} to parse with "
          f"{args.model}; prompt {args.prompt.name} "
          f"({'placeholder' if meta['prompt']['placeholder_found'] else 'as system message'})")

    if todo:
        from grounding.parsing.openai_backend import OpenAIChat
        chat = OpenAIChat(args.model, workers=args.workers)
        t0 = time.time()
        with open(out, "a") as fh:
            for start in range(0, len(todo), args.batch_size):
                chunk = todo[start:start + args.batch_size]
                pairs = [messages_for(prompt, system, args.placeholder, r["sentence"])
                         for r in chunk]
                # One system message per call: group by it (constant in practice)
                results = [chat.sample(sys_msg, user, n=1, temperature=args.temperature,
                                       max_tokens=args.max_tokens, seed=args.seed)
                           for sys_msg, user in pairs] if args.workers <= 1 else \
                    _concurrent(chat, pairs, args)
                for r, res in zip(chunk, results):
                    reply = res.texts[0]
                    fh.write(json.dumps({
                        **r, "json_obj": program_of(reply), "raw": reply,
                        "finish_reason": res.finish_reasons[0],
                        "usage": {k: res.usage.get(k) for k in
                                  ("prompt_tokens", "completion_tokens", "total_tokens")},
                        "system_fingerprint": res.system_fingerprint,
                        "source": "lasp_gpt4o_dev"}, ensure_ascii=False) + "\n")
                fh.flush()
                n = start + len(chunk)
                rate = n / max(time.time() - t0, 1e-9)
                print(f"[{n}/{len(todo)}] {rate * 60:.0f} rows/min, ETA "
                      f"{(len(todo) - n) / rate / 60:.0f} min", flush=True)

    written = [json.loads(l) for l in open(out) if l.strip()]
    totals = [w["usage"]["total_tokens"] for w in written
              if (w.get("usage") or {}).get("total_tokens") is not None]
    meta.update(n_rows=len(written),
                without_program=sum(w["json_obj"] is None for w in written),
                tokens_per_query={"mean": statistics.fmean(totals) if totals else None,
                                  "n": len(totals)})
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out}: {len(written)} rows, {meta['without_program']} without a "
          f"program, {meta['tokens_per_query']['mean'] or 0:.0f} tokens per query")
    return 0


def _concurrent(chat, pairs, args):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(args.workers) as pool:
        return list(pool.map(lambda p: chat.sample(p[0], p[1], n=1,
                                                   temperature=args.temperature,
                                                   max_tokens=args.max_tokens,
                                                   seed=args.seed), pairs))


if __name__ == "__main__":
    raise SystemExit(main())
