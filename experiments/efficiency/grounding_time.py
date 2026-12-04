#!/usr/bin/env python3
"""Grounding time per query: parse, build the query's features, execute.

LaSP reports "average grounding time" per referring expression on a random
Nr3D sample (their Table 2). This measures the same for one parser arm on this
machine: a seeded random sample of test expressions, one query at a time
(batch size 1, no concurrency), each through the whole online path

    parse     render the prompt, generate (greedy, under the grammar unless
              --no-grammar), check the tree (to_executable)
    features  the scene features this query's program needs (CLIP head and
              anchor classes, relation encoders, colour), for its scene
    execute   the resolver and the top-k prediction

Scenes are loaded (from disk) before the clock starts, as a robot holds its
scene in memory; the models are loaded and warmed up on --warmup queries that
are not in the sample. CUDA work is synchronised before every reading.

    # a LoRA student (its selected adapter from the grid)
    python -m experiments.efficiency.grounding_time --arm student
    # a zero-shot teacher: llama-server must serve that teacher's GGUF
    python -m experiments.efficiency.grounding_time --arm teacher_qwen \\
        --note "llama-server -ngl 99 --n-cpu-moe 16 -c 16384 -np 8"
    # GPT-4o (OPENAI_API_KEY; always without the grammar)
    python -m experiments.efficiency.grounding_time --arm teacher_gpt4o
    # grounding only, for an ablation cell, on the arm's stored parses of the
    # same sample (no model, no server): features + execution under that cell
    python -m experiments.efficiency.grounding_time --arm student \
        --representation lasp --executor lasp --grounding-only

Writes artifacts/results/efficiency/time/<arm>[_nogrammar][__<rep>__<exec>]
[_grounding].json: every query's
stage times and tokens, the mean/median/sd/p90 per stage, and the machine.
Compare arms only across runs on the same machine and llama-server settings.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import sys
import time
from pathlib import Path

from grounding.paths import CORPORA, REPO_ROOT, RESULTS

OUT = RESULTS / "efficiency" / "time"
ROWS = CORPORA / "nr3d_test.csv"


# --- statistics -----------------------------------------------------------------

def describe(values) -> dict:
    values = [float(v) for v in values]
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {"n": len(values), "mean": round(statistics.fmean(values), 4),
            "median": round(statistics.median(values), 4),
            "sd": round(statistics.pstdev(values), 4),
            "p90": round(ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))], 4),
            "min": round(ordered[0], 4), "max": round(ordered[-1], 4)}


def summarise(records: list[dict]) -> dict:
    stages = ("parse_s", "features_s", "execute_s", "grounding_s", "total_s",
              "prompt_tokens", "completion_tokens", "tokens")
    out = {k: describe([r[k] for r in records if r.get(k) is not None]) for k in stages}
    scored = [r for r in records if r.get("correct") is not None]
    out["accuracy_on_sample_pp"] = (round(100 * sum(r["correct"] for r in scored)
                                          / len(records), 2) if records else None)
    out["executable"] = sum(r.get("outcome") == "ok" for r in records)
    return out


# --- the machine ------------------------------------------------------------

def machine(note: str | None = None, server_props: dict | None = None) -> dict:
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "cpu": _cpu_name()}
    try:
        import torch
        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = p.name
            info["gpu_memory_gb"] = round(p.total_memory / 2 ** 30, 1)
    except ImportError:
        pass
    if server_props:
        info["llama_server"] = {k: server_props.get(k) for k in
                                ("model_path", "total_slots", "build_info")
                                if k in server_props}
        gen = server_props.get("default_generation_settings") or {}
        if "n_ctx" in gen:
            info["llama_server"]["n_ctx"] = gen["n_ctx"]
    if note:
        info["note"] = note
    return info


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


# --- the sample ------------------------------------------------------------------

def load_test_rows(path: Path) -> list[dict]:
    import csv
    rows = []
    with open(path, newline="") as fh:
        for idx, r in enumerate(csv.DictReader(fh)):
            rows.append({"row_idx": idx, "scan_id": r["scan_id"],
                         "target_id": int(r["target_id"]),
                         "sentence": r["utterance"]})
    return rows


def draw(rows, n: int, warmup: int, seed: int):
    """(sample, warm-up rows): disjoint, seeded."""
    picked = random.Random(seed).sample(range(len(rows)), min(len(rows), n + warmup))
    return [rows[i] for i in picked[warmup:]], [rows[i] for i in picked[:warmup]]


# --- parsers -----------------------------------------------------------------------

class Parser:
    """One query in, (text, prompt tokens, completion tokens) out."""
    name = "parser"
    server_props: dict | None = None

    def __call__(self, sentence: str):
        raise NotImplementedError


class HFParser(Parser):
    def __init__(self, model, adapter, *, grammar, max_tokens, style="sft",
                 quantize="none", device="auto", dtype="auto"):
        from grounding.parsing.generation import load_model
        self.model, self.tok, self.sampler = load_model(
            model, adapter, quantize=quantize, device=device, dtype=dtype)
        self.grammar, self.max_tokens, self.style = grammar, max_tokens, style
        self.name = f"hf:{model}" + (f"+{Path(adapter).name}" if adapter else "")

    def __call__(self, sentence):
        from grounding.parsing.generation import batch_generate, encode_chat, template_prompt
        from grounding.parsing.tree import TREE_PROMPTS, DEFAULT_PROMPT, user_turn
        system = TREE_PROMPTS[DEFAULT_PROMPT]
        ids = (template_prompt(self.tok, system, user_turn(sentence)) if self.style == "rollout"
               else encode_chat(self.tok, system, user_turn(sentence)))
        resp = batch_generate(self.model, self.tok, [ids], max_tokens=self.max_tokens,
                              sampler=self.sampler, grammar=self.grammar)
        return resp.texts[0], resp.prompt_tokens[0], resp.completion_tokens[0]


class LlamaParser(Parser):
    def __init__(self, teacher, *, grammar, max_tokens, url):
        from grounding.parsing.llamacpp_backend import (LlamaCppServer,
                                                        load_template_tokenizer)
        from grounding.parsing.models import template_tokenizer
        self.server = LlamaCppServer(url, workers=1)
        self.server_props = self.server.wait_ready()
        gguf = self.server.model_name(self.server_props)
        try:
            name = template_tokenizer(None, teacher=teacher, gguf=gguf)
        except ValueError as e:
            sys.exit(str(e))
        self.tok = load_template_tokenizer(name)
        self.grammar, self.max_tokens = grammar, max_tokens
        self.name = f"llamacpp:{gguf}"

    def __call__(self, sentence):
        from grounding.parsing.generation import template_prompt
        from grounding.parsing.tree import TREE_PROMPTS, DEFAULT_PROMPT, user_turn
        text = template_prompt(self.tok, TREE_PROMPTS[DEFAULT_PROMPT], user_turn(sentence),
                               tokenize=False)
        out = self.server.complete(text, max_tokens=self.max_tokens, temperature=0.0,
                                   seed=None, grammar=self.grammar)
        prompt = len(self.tok.encode(text, add_special_tokens=False))
        generated = out.tokens + (1 if out.stop_type in ("eos", "word") else 0)
        return out.text, prompt, generated


class OpenAIParser(Parser):
    def __init__(self, model, *, max_tokens, seed=0):
        from grounding.parsing.openai_backend import OpenAIChat
        self.chat = OpenAIChat(model, workers=1)
        self.max_tokens, self.seed = max_tokens, seed
        self.name = f"openai:{model}"

    def __call__(self, sentence):
        from grounding.parsing.tree import TREE_PROMPTS, DEFAULT_PROMPT, user_turn
        res = self.chat.sample(TREE_PROMPTS[DEFAULT_PROMPT], user_turn(sentence), n=1,
                               temperature=0.0, max_tokens=self.max_tokens, seed=self.seed)
        return (res.texts[0], res.usage.get("prompt_tokens"),
                res.usage.get("completion_tokens"))


def parser_for(args) -> Parser:
    from experiments.ablation import design as D
    from experiments.parser_adaptation import teacher_student_grid as grid
    from grounding.parsing.openai_backend import DEFAULT_OPENAI_MODEL
    from grounding.parsing.tree import DEFAULT_PROMPT, grammar_for

    if args.arm not in D.PARSER_ARMS:
        sys.exit(f"unknown arm {args.arm!r}; one of {sorted(D.PARSER_ARMS)}")
    arm = D.PARSER_ARMS[args.arm]
    constrained = not args.no_grammar and arm.teacher != "gpt4o"
    grammar = grammar_for(DEFAULT_PROMPT, enabled=constrained)
    if arm.student is not None:
        pair = grid.Pair(arm.student, arm.teacher)
        run = grid.selected_run(pair)
        if not run:
            sys.exit(f"{pair.selection} is missing: train and select {args.arm} first")
        return HFParser(pair.model, str(REPO_ROOT / pair.adapters / run), grammar=grammar,
                        max_tokens=args.max_tokens or 256, style="sft",
                        quantize=args.quantize, device=args.device, dtype=args.dtype)
    if arm.teacher == "gpt4o":
        return OpenAIParser(DEFAULT_OPENAI_MODEL, max_tokens=args.max_tokens or 320)
    return LlamaParser(arm.teacher, grammar=grammar, max_tokens=args.max_tokens or 320,
                       url=args.server_url)


# --- grounding ---------------------------------------------------------------------

class Grounder:
    """Features and execution of one program, on a scene already in memory.

    One ablation cell: ``representation`` extended or lasp, ``executor``
    thesis, lasp or selected (experiments/paper/cells.py builds it the way the
    ablation scores it).
    """

    def __init__(self, representation="extended", executor="thesis", selection=None):
        from experiments.paper.cells import REPRESENTATIONS, cell_tree
        from grounding.resolution import engine
        self.representation = representation
        self.tree_name = REPRESENTATIONS[representation]
        engine.bind(self.tree_name)
        self.engine = engine
        self.tree = cell_tree(representation, executor, selection)
        self.scenes = engine.Scenes(representation=self.tree_name)

    def preload(self, scan_ids):
        for s in sorted(set(scan_ids)):
            self.scenes.load(s)

    def __call__(self, scan_id, program, target_id):
        import torch
        from experiments.paper.cells import wanted_concepts
        from grounding.resolution.ranking import predicted_index

        scene = self.scenes.load(scan_id)
        names = sorted(wanted_concepts(self.tree, self.representation, [program]))
        _sync()
        t0 = time.perf_counter()
        with self.engine.inside_tree(self.tree_name):
            concepts = self.tree.get_all_features(scan_id, names, self.scenes, "gt")
        _sync()
        t1 = time.perf_counter()
        valid = torch.arange(len(scene["pred_locs"])).to(self.tree.device)
        score = self.tree.parse("", program, concepts, valid)
        pred = predicted_index(score)
        _sync()
        t2 = time.perf_counter()
        ids = [int(i) for i in scene["obj_ids"]]
        return t1 - t0, t2 - t1, ids[pred] == int(target_id)


class StoredParser(Parser):
    """--grounding-only: the arm's stored test parse of each row, untimed."""

    def __init__(self, parses_path):
        self.programs = {}
        for line in open(parses_path):
            if line.strip():
                r = json.loads(line)
                self.programs[int(r["row_idx"])] = r.get("json_obj")
        self.name = f"stored:{Path(parses_path).name}"


def ground_stored(row, programs: dict, grounder) -> dict:
    """Grounding only: features + execution of the row's stored program."""
    program = programs.get(int(row["row_idx"]))
    rec = {"row_idx": row["row_idx"], "scan_id": row["scan_id"], "parse_s": None,
           "prompt_tokens": None, "completion_tokens": None, "tokens": None,
           "outcome": "ok" if program else "no_program",
           "features_s": None, "execute_s": None, "correct": None}
    if program is not None:
        try:
            feat, ex, ok = grounder(row["scan_id"], program, row["target_id"])
            rec.update(features_s=feat, execute_s=ex, correct=ok)
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
    rec["grounding_s"] = (rec["features_s"] or 0.0) + (rec["execute_s"] or 0.0)
    rec["total_s"] = rec["grounding_s"]
    return rec


def output_tag(arm: str, representation: str, executor: str, no_grammar: bool,
               grounding_only: bool) -> str:
    tag = arm + ("_nogrammar" if no_grammar and arm != "teacher_gpt4o" else "")
    if (representation, executor) != ("extended", "thesis"):
        tag += f"__{representation}__{executor}"
    return tag + ("_grounding" if grounding_only else "")


def time_query(row, parser: Parser, grounder) -> dict:
    from grounding.parsing.tree import parse_generation

    _sync()
    t0 = time.perf_counter()
    text, prompt_tokens, completion_tokens = parser(row["sentence"])
    _, program, outcome = parse_generation(text.split("<|im_end|>")[0])
    _sync()
    parse_s = time.perf_counter() - t0
    rec = {"row_idx": row["row_idx"], "scan_id": row["scan_id"], "parse_s": parse_s,
           "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
           "tokens": (None if prompt_tokens is None or completion_tokens is None
                      else prompt_tokens + completion_tokens),
           "outcome": outcome, "features_s": None, "execute_s": None, "correct": None}
    if program is not None:
        try:
            feat, ex, ok = grounder(row["scan_id"], program, row["target_id"])
            rec.update(features_s=feat, execute_s=ex, correct=ok)
        except Exception as e:        # a miss, timed as far as it got
            rec["error"] = f"{type(e).__name__}: {e}"
    grounding = (rec["features_s"] or 0.0) + (rec["execute_s"] or 0.0)
    rec["grounding_s"] = grounding
    rec["total_s"] = parse_s + grounding
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, help="ablation parser arm")
    ap.add_argument("--n", type=int, default=200, help="queries in the sample")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", type=Path, default=ROWS)
    ap.add_argument("--no-grammar", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="default: 256 for students, 320 for teachers (as the parses)")
    ap.add_argument("--server-url", default="http://127.0.0.1:8080")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--quantize", default="none", choices=["none", "8bit", "4bit"])
    ap.add_argument("--representation", choices=["extended", "lasp"], default="extended")
    ap.add_argument("--executor", choices=["thesis", "lasp", "selected"], default="thesis",
                    help="selected = the dev-chosen mapping (selection.json)")
    ap.add_argument("--selection", default=None,
                    help="with --executor selected: the mapping file (default "
                         "artifacts/results/executor/selection.json)")
    ap.add_argument("--grounding-only", action="store_true",
                    help="time features + execution only, on the arm's stored test "
                         "parses of the same sample (no model, no server); the "
                         "parse time comes from the arm's full timing run")
    ap.add_argument("--note", default=None,
                    help="free text recorded with the machine, e.g. the "
                         "llama-server command line")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    rows = load_test_rows(args.rows if args.rows.is_absolute() else REPO_ROOT / args.rows)
    sample, warm = draw(rows, args.n, args.warmup, args.seed)
    if args.grounding_only:
        from experiments.ablation import design as D
        parses = REPO_ROOT / D.parses_for(args.arm, not args.no_grammar)
        if not parses.exists():
            sys.exit(f"no stored parses for {args.arm}: {parses}")
        parser = StoredParser(parses)
        step = lambda row: ground_stored(row, parser.programs, grounder)  # noqa: E731
    else:
        parser = parser_for(args)
        step = lambda row: time_query(row, parser, grounder)  # noqa: E731
    grounder = Grounder(args.representation, args.executor, args.selection)
    print(f"loading {len({r['scan_id'] for r in sample + warm})} scenes (not timed) ...")
    grounder.preload(r["scan_id"] for r in sample + warm)
    for row in warm:
        step(row)
    records = []
    for i, row in enumerate(sample, 1):
        records.append(step(row))
        if i % 25 == 0:
            done = summarise(records)
            print(f"  [{i}/{len(sample)}] mean total {done['total_s']['mean']:.3f}s",
                  flush=True)
    report = {
        "producer": "experiments/efficiency/grounding_time.py",
        "command": " ".join(sys.argv), "arm": args.arm, "parser": parser.name,
        "grammar": not args.no_grammar and args.arm != "teacher_gpt4o",
        "cell": {"representation": args.representation, "executor": args.executor},
        "grounding_only": args.grounding_only,
        "sample": {"rows": str(args.rows), "n": len(sample), "seed": args.seed,
                   "warmup": args.warmup},
        "machine": machine(args.note, parser.server_props),
        "summary": summarise(records), "queries": records,
        "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    tag = output_tag(args.arm, args.representation, args.executor, args.no_grammar,
                     args.grounding_only)
    out = args.out or OUT / f"{tag}.json"
    out = out if out.is_absolute() else REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    s = report["summary"]
    print(f"\n{args.arm}: {len(records)} queries on {report['machine'].get('gpu', 'CPU')}")
    for k in ("parse_s", "features_s", "execute_s", "total_s", "tokens"):
        d = s[k]
        if d.get("n"):
            print(f"  {k:<18} mean {d['mean']:<10} median {d['median']:<10} p90 {d['p90']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
