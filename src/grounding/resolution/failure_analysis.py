"""Sort grounding failures into pipeline-ordered categories, and attribute causes.

Two analyses live here. ``classify`` (below) gives each failure the first
category that applies in pipeline order; it labels what is wrong with the
program, which need not be why the target lost. ``attribute`` (end of file)
assigns each failure ONE cause from which kinds of evidence score the chosen
object above the target (class, conditions, both, or a tie); the causes are
mutually exclusive without any rule order. It is the analysis the paper reports.

The pipeline-ordered categories:

A failure is a row whose predicted object is not the annotated target. Each one
gets ONE primary category, the first that applies in pipeline order, so the
categories add up to the number of failures:

  no_program         the parser produced no executable program
  execution_error    the program raised during execution
  no_category        the head is a place word (corner, middle, room, center):
                     the resolver returns a flat score
  wrong_head         the target is not a member of the head category the program
                     asks for: the parser named the wrong object class, or CLIP
                     maps the head to another label
  other_class        the target's class is requested, but an object of ANOTHER
                     class won (near-synonym labels share category evidence)
  underspecified     same-class distractor won and the program has no condition
                     (no relation, no colour) to tell them apart
  tie                conditions exist but give the target and the winner the same
                     score; the argmax broke the tie against the target
  conditions_wrong   no condition prefers the target; at least one prefers the
                     winner (the evidence itself points at the wrong object)
  outweighed         some conditions prefer the target, others prefer the
                     winner, and the product chose the winner
  unexplained        none of the above (a guard; expected to stay empty)

Within the last three, each condition that prefers the winner is listed with
tags (view-dependent predicate, ambiguous anchor, ranked, negated, colour), and
it is "decisive" when leaving only that factor out makes the target the strict
winner (a tie does not count, since the argmax would break it by index).

Membership in a category is peak-relative category evidence above 0.5, the same
rule the resolver uses for anchors and ordinals.
"""

from __future__ import annotations

import torch

from grounding.parsing.cues import cue_set
from grounding.representation.encoders.ordinal import membership

__all__ = ["CATEGORIES", "EVIDENCE_CATEGORIES", "VIEW_DEPENDENT", "classify",
           "program_cues", "dropped_cues", "colour_words",
           # outcome-based attribution (one cause per failure)
           "attribute", "attribute_unscored", "cause_table", "CAUSES",
           "ATTRIBUTION_CAUSES", "dropped_tree_cues", "stated_relations"]

CATEGORIES = ("no_program", "execution_error", "no_category", "wrong_head",
              "other_class", "underspecified", "tie", "conditions_wrong",
              "outweighed", "unexplained")
EVIDENCE_CATEGORIES = ("tie", "conditions_wrong", "outweighed")

#: Predicates whose truth depends on where the speaker stands.
VIEW_DEPENDENT = frozenset({"left", "right", "front", "back", "behind", "facing"})

MEMBER_THRESH = 0.5
_REL_TOL = 1e-6

#: Lowered relation names -> the v4 cue namespace of ``parsing.cues``.
_LOWERED_TO_CUE = {
    "larger": "large", "bigger": "large", "largest": "large", "longer": "large",
    "smaller": "small", "shorter": "small", "smallest": "small",
    "higher": "high", "taller": "high", "highest": "high", "upper": "high",
    "lower": "low", "lowest": "low",
    "on the floor": "on_the_floor", "against wall": "against_wall",
    "corner": "at_corner", "isolation": "isolated", "alone": "isolated",
    "by itself": "isolated", "lone": "isolated",
    "closer": "close", "closest": "close", "farthest": "far", "furthest": "far",
    "on the top": "on top", "cross": "across",
}

_COLOUR_WORDS = ("black", "white", "gray", "grey", "brown", "red", "orange",
                 "yellow", "green", "blue", "purple", "pink", "beige", "tan",
                 "silver", "metal", "metallic", "wooden", "wood", "dark", "light",
                 "bright")


def _walk(node):
    if not isinstance(node, dict):
        return
    yield node
    for relation in node.get("relations") or []:
        for child in relation.get("objects") or relation.get("anchors") or []:
            yield from _walk(child)


def program_cues(program):
    """Cue concepts a lowered program encodes, at every level."""
    out = set()
    for node in _walk(program):
        for relation in node.get("relations") or []:
            name = str(relation.get("relation_name"))
            out.add(_LOWERED_TO_CUE.get(name, name))
    return out


def dropped_cues(sentence, program):
    """Cue concepts the sentence names that the program does not encode."""
    return sorted(cue_set(sentence or "") - program_cues(program or {}))


def colour_words(sentence):
    words = set((sentence or "").lower().replace(",", " ").replace(".", " ").split())
    return sorted(words & set(_COLOUR_WORDS))


def _prefers(t, p):
    scale = max(abs(t), abs(p), 1e-12)
    if p - t > _REL_TOL * scale:
        return "winner"
    if t - p > _REL_TOL * scale:
        return "target"
    return "neutral"


def classify(*, target, pred, labels, score, top, rel_meta):
    """Primary category and evidence detail for one failure.

    target, pred  candidate indices (positions in the scene's object list)
    labels        semantic label per candidate
    score         the engine's final score vector
    top           depth-0 trace factors (kind, name, vec), as ``tracing`` records
    rel_meta      per depth-0 ``rel`` factor: {"negated": bool, "multiplicity": int|None}
    """
    cat = next((f for f in top if f["kind"] == "cat"), None)
    if cat is None:
        return {"category": "no_category", "factors": [], "against": []}
    member = membership(cat["vec"])
    detail = {"head": cat["name"], "target_label": labels[target],
              "pred_label": labels[pred],
              "target_membership": round(float(member[target]), 4)}
    if float(member[target]) < MEMBER_THRESH:
        return {"category": "wrong_head", **detail, "factors": [], "against": []}
    if labels[pred] != labels[target]:
        return {"category": "other_class", **detail, "factors": [], "against": []}

    evidence = [f for f in top if f["kind"] in ("rel", "color")]
    if not evidence:
        return {"category": "underspecified", **detail, "factors": [], "against": []}

    appearance = torch.minimum(torch.ones_like(cat["vec"]), cat["vec"])
    rel_iter = iter(rel_meta)
    factors = []
    for f in evidence:
        meta = next(rel_iter) if f["kind"] == "rel" else {}
        name = f["name"].split("|")[0]
        t, p = float(f["vec"][target]), float(f["vec"][pred])
        tags = []
        if f["kind"] == "color":
            tags.append("colour")
        if name in VIEW_DEPENDENT:
            tags.append("view_dependent")
        if f["name"].endswith("|ranked"):
            tags.append("ranked")
        if meta.get("negated"):
            tags.append("negated")
        if (meta.get("multiplicity") or 0) >= 2:
            tags.append("ambiguous_anchor")
        factors.append({"kind": f["kind"], "name": f["name"], "target": round(t, 6),
                        "winner": round(p, 6), "prefers": _prefers(t, p),
                        "tags": tags, "vec": f["vec"]})

    # Leave-one-out: would the target win without this factor?
    for i, fac in enumerate(factors):
        s = appearance.clone()
        for j, other in enumerate(factors):
            if j != i:
                s = s * other["vec"]
        others = torch.cat([s[:target], s[target + 1:]])
        fac["decisive"] = (fac["prefers"] == "winner"
                           and bool((s[target] > others).all()))
    for fac in factors:
        del fac["vec"]

    against = [f for f in factors if f["prefers"] == "winner"]
    pro = [f for f in factors if f["prefers"] == "target"]
    if _prefers(float(score[target]), float(score[pred])) == "neutral":
        category = "tie"
    elif against and not pro:
        category = "conditions_wrong"
    elif against:
        category = "outweighed"
    else:
        # Nothing favours the winner yet it scored higher; should not happen
        # for same-label candidates, whose category evidence is identical
        category = "unexplained"
    return {"category": category, **detail, "factors": factors,
            "against": [f["name"] for f in against]}


# ===========================================================================
# Outcome-based attribution: one cause per failure
# ===========================================================================
#
# ``classify`` above labels what is wrong with a failed program. ``attribute``
# instead states, without tuning or rule order, which evidence scored the
# object the system chose above the target. The final score is a product of
# evidence terms,
#
#     s = class * colour * condition_1 * ... * condition_C
#
# (class = min(1, category evidence); colour and the top-level conditions as
# the resolver traced them; a condition's anchors are inside its term). For a
# failure with chosen object W and target T, a term FAVOURS W when its value
# for W is higher than for T (relative tolerance 1e-6, the float guard used
# for ties). The causes are mutually exclusive and need no order:
#
#   no_program             the parser gave no executable program
#   execution_error        the program raised during execution
#   tie                    T and W have the same score: no evidence separates
#                          them and the tie-break chose W
#   class                  only class evidence favours W
#   conditions             only conditions (relations or colour) favour W
#   class_and_conditions   both favour W
#   unexplained            guard: W scores higher but no term favours it
#                          (only if the terms do not multiply back to the score)
#
# Since s_W > s_T, at least one term favours W in every failure that is not a
# tie, so the last case should stay empty. Which terms favour W, and which
# favour T, is recorded per failure for further breakdowns (e.g. by relation).

def stated_relations(sentence: str) -> frozenset[str]:
    """Tree relation names whose cue the sentence states (lexical scanner)."""
    from grounding.parsing.cues import TREE_NAME_OF_CUE
    return frozenset(TREE_NAME_OF_CUE[c] for c in cue_set(sentence or "")
                     if c in TREE_NAME_OF_CUE)


def dropped_tree_cues(sentence: str, program) -> list[str]:
    """Tree relation names the sentence states that the program never uses
    (descriptive, for the CSV; not part of the cause)."""
    used = set()
    for node in _walk(program or {}):
        for rel in node.get("relations") or []:
            used.add(rel.get("relation_name"))
    return sorted(stated_relations(sentence) - used)


#: cause -> label used in tables
CAUSES = {
    "no_program": "No executable program",
    "execution_error": "Execution error",
    "tie": "Tie between target and chosen object",
    "class": "Class evidence favours the chosen object",
    "conditions": "Conditions favour the chosen object",
    "class_and_conditions": "Class evidence and conditions favour the chosen object",
    "unexplained": "Unexplained",
}

ATTRIBUTION_CAUSES = tuple(CAUSES)


def _favours(t: float, w: float) -> str:
    """'chosen' if the term scores W above T, 'target' if below, else 'neither'."""
    side = _prefers(t, w)
    return {"winner": "chosen", "target": "target"}.get(side, "neither")


def _cause(cause, **extra):
    return {"cause": cause, "label": CAUSES[cause], **extra}


def attribute_unscored(outcome: str | None) -> dict:
    """Cause of a failure whose program never ran (no program / execution error)."""
    if outcome == "execution_error":
        return _cause("execution_error")
    return _cause("no_program", outcome=outcome)


def attribute(*, target, pred, labels, score, top, color_mode="product", **_ignored) -> dict:
    """One cause for one failure: which kinds of evidence score ``pred`` above ``target``.

    ``top`` is the resolver's depth-0 trace (kinds cat / color / rel) as for
    :func:`classify`. See the comment block above for the definitions.
    """
    cat = next((f for f in top if f["kind"] == "cat"), None)
    terms = []
    if cat is not None:
        terms.append({"kind": "class", "name": cat["name"],
                      "vec": torch.minimum(torch.ones_like(cat["vec"]), cat["vec"])})
    colour = next((f for f in top if f["kind"] == "color"), None)
    if colour is not None:
        if color_mode != "product" and terms:
            # min mode folds colour into the class term
            terms[0]["vec"] = torch.minimum(terms[0]["vec"], colour["vec"])
        else:
            terms.append({"kind": "colour", "name": colour["name"], "vec": colour["vec"]})
    for f in top:
        if f["kind"] == "rel":
            terms.append({"kind": "relation", "name": f["name"], "vec": f["vec"]})

    rebuilt = None
    for t in terms:
        rebuilt = t["vec"].clone() if rebuilt is None else rebuilt * t["vec"]
    rebuilt_ok = rebuilt is None or bool(torch.allclose(
        rebuilt, score.to(rebuilt.dtype), rtol=1e-4, atol=1e-12))

    rows = []
    for t in terms:
        rows.append({"kind": t["kind"], "name": t["name"],
                     "target": round(float(t["vec"][target]), 6),
                     "chosen": round(float(t["vec"][pred]), 6),
                     "favours": _favours(float(t["vec"][target]), float(t["vec"][pred]))})
    for_chosen = [r for r in rows if r["favours"] == "chosen"]
    detail = {"target_label": labels[target], "chosen_label": labels[pred],
              "head": cat["name"] if cat else None, "rebuilt_ok": rebuilt_ok,
              "terms": rows,
              "favour_chosen": [r["name"] if r["kind"] != "class" else "class"
                                for r in for_chosen],
              "favour_target": [r["name"] if r["kind"] != "class" else "class"
                                for r in rows if r["favours"] == "target"]}

    if _prefers(float(score[target]), float(score[pred])) == "neutral":
        return _cause("tie", **detail)
    class_side = any(r["kind"] == "class" for r in for_chosen)
    condition_side = any(r["kind"] != "class" for r in for_chosen)
    if class_side and condition_side:
        return _cause("class_and_conditions", **detail)
    if class_side:
        return _cause("class", **detail)
    if condition_side:
        return _cause("conditions", **detail)
    return _cause("unexplained", **detail)


def cause_table(attributions, n_rows: int) -> list[dict]:
    """Counts per cause, in CAUSES order (zeros kept), with shares."""
    from collections import Counter
    counts = Counter(a["cause"] for a in attributions)
    n_fail = len(attributions)
    return [{"cause": c, "label": CAUSES[c], "n": counts[c],
             "pct_of_failures": round(100 * counts[c] / n_fail, 2) if n_fail else 0.0,
             "pct_of_rows": round(100 * counts[c] / n_rows, 2) if n_rows else 0.0}
            for c in CAUSES]
