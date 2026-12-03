"""Sort grounding failures into pipeline-ordered categories, and attribute causes.

Two analyses live here. ``classify`` (below) gives each failure the first
category that applies in pipeline order; it labels what is wrong with the
program, which need not be why the target lost. ``attribute`` (end of file)
assigns each failure ONE cause by counterfactual repair of the score terms --
"class evidence favours the wrong candidate: the head names another object" --
and is the outcome-based analysis the paper reports.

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
           "attribute", "attribute_unscored", "cause_table", "ORIGINS", "EVIDENCE",
           "COMPONENTS", "ATTRIBUTION_EVIDENCE", "dropped_tree_cues",
           "stated_relations", "frame_stated"]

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
# ``classify`` above labels what is wrong with a failed program; a label such
# as wrong_head does not say that the wrong head is WHY the target lost.
# ``attribute`` assigns every failure one cause by counterfactual repair of the
# score itself. The final score is a product of evidence terms,
#
#     s = class * colour * condition_1 * ... * condition_C
#
# (class = min(1, category evidence); colour and the top-level conditions as
# the resolver traced them). A term is DECISIVE when repairing it alone -- giving
# the target that term's best value in the scene, every other term unchanged --
# makes the target the system's prediction. The cause of a failure is then:
#
#   1. no_program / execution_error           nothing was scored
#   2. no_class_evidence                      the head is a place word, every
#                                             object scores the same
#   3. class      (decisive)                  class evidence favours the wrong
#                                             candidate
#   4. colour / condition (decisive)          that term favours the wrong
#                                             candidate; with several decisive
#                                             conditions, the one with the
#                                             largest deficit against the winner
#   5. combined                               no single term is decisive, but
#                                             repairing every term the target
#                                             does not top is
#   6. tie                                    target and winner score the same;
#                                             the tie was broken against the target
#   7. unexplained                            none of the above (guard)
#
# Class goes first when it is decisive: it is upstream of the conditions, and a
# wrong class makes the condition scores of the remaining objects moot.
# Every cause also gets an ORIGIN -- why that term pointed the wrong way --
# from fixed rules on the program, the sentence and the scene, and the
# pipeline COMPONENT that origin belongs to (parser, representation,
# executor). Origins of conditions are lexical heuristics (see ORIGINS); the
# evidence part of the cause is exact.

COMPONENTS = ("parser", "representation", "executor")

#: origin -> (component, phrase used in the cause sentence)
ORIGINS = {
    # nothing scored
    "invalid_tree": ("parser", "the parser's output is outside the grammar"),
    "no_json": ("parser", "the parser produced no readable program (often cut off)"),
    "execution_error": ("executor", "the program raised during execution"),
    # class
    "place_word_head": ("parser", "the head is a place word, not an object"),
    "wrong_head": ("parser", "the head names another object in the sentence"),
    "head_label_mismatch": ("representation",
                            "the head names the target's class, but the head-to-"
                            "label match prefers another label"),
    "near_synonym_labels": ("representation",
                            "the head matches the target's label and another "
                            "object's label, and the other scores higher"),
    "synonym_not_label": ("representation",
                          "the sentence calls the target by a word that is not "
                          "its label"),
    # colour
    "colour_not_stated": ("parser", "the colour is not in the sentence"),
    "colour_misattached": ("parser", "the colour describes another object in the "
                                     "sentence"),
    "colour_encoder": ("representation", "the colour encoder scores the target low"),
    # conditions
    "condition_not_stated": ("parser", "the sentence does not state this relation"),
    "observer_frame_stated": ("representation",
                              "view-dependent relation; the sentence states a "
                              "viewpoint the fixed frame ignores"),
    "observer_frame": ("representation",
                       "view-dependent relation evaluated in the fixed frame"),
    "anchor_not_in_scene": ("representation",
                            "the anchor's class is not among the scene's labels"),
    "ambiguous_anchor": ("executor",
                         "several objects could be the anchor; binding sums over them"),
    "negation": ("executor", "the relation is negated"),
    "superlative": ("executor", "ordinal or superlative ranking"),
    "encoder_geometry": ("representation",
                         "the encoder's geometry disagrees with the annotation"),
    # combined / tie
    "several_conditions": ("representation",
                           "several conditions each favour other objects; no "
                           "single one is decisive"),
    "class_and_conditions": ("representation",
                             "class evidence and conditions both favour other "
                             "objects; neither alone is decisive"),
    "dropped_cue": ("parser", "the sentence states a distinguishing cue the "
                              "program lacks"),
    "no_cue": ("parser", "the program has no condition that separates them and "
                         "the sentence states none the vocabulary has"),
    "equal_conditions": ("representation",
                         "the conditions give target and winner the same score"),
    "unexplained": ("executor", "no rule applies"),
}

#: evidence -> phrase for the cause sentence
EVIDENCE = {
    "no_program": "no program",
    "execution_error": "execution failed",
    "no_class_evidence": "no class evidence",
    "class": "class evidence favours the wrong candidate",
    "colour": "colour evidence favours the wrong candidate",
    "condition": "a condition favours the wrong candidate",
    "combined": "several terms together favour the wrong candidate",
    "tie": "the evidence does not separate target and winner",
    "unexplained": "unexplained",
}

ATTRIBUTION_EVIDENCE = tuple(EVIDENCE)

#: Phrases that state where the speaker stands or looks
_FRAME_PHRASES = ("facing", "if you", "when you", "as you", "you are", "you're",
                  "your ", "standing", "looking", "walk in", "enter", "from the door",
                  "from the entrance", "sitting on", "sit on", "lying on")

_PLACE_HEADS = ("corner", "middle", "room", "center")


def _singular(word: str) -> str:
    w = word.lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith(("ses", "xes", "ches", "shes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _words(text) -> list[str]:
    import re
    return [_singular(w) for w in re.findall(r"[a-z]+", str(text or "").lower())]


def _shares_word(a, b) -> bool:
    return bool(set(_words(a)) & set(_words(b)))


def stated_relations(sentence: str) -> frozenset[str]:
    """Tree relation names whose cue the sentence states (lexical scanner)."""
    from grounding.parsing.cues import TREE_NAME_OF_CUE
    return frozenset(TREE_NAME_OF_CUE[c] for c in cue_set(sentence or "")
                     if c in TREE_NAME_OF_CUE)


def dropped_tree_cues(sentence: str, program) -> list[str]:
    """Tree relation names the sentence states that the program never uses."""
    used = set()
    for node in _walk(program or {}):
        for rel in node.get("relations") or []:
            used.add(rel.get("relation_name"))
    return sorted(stated_relations(sentence) - used)


def frame_stated(sentence: str) -> bool:
    s = f" {str(sentence or '').lower()} "
    return any(p in s for p in _FRAME_PHRASES)


def _wins(vec, target, predict) -> bool:
    return int(predict(vec)) == int(target)


def _product(terms):
    out = None
    for t in terms:
        out = t["vec"].clone() if out is None else out * t["vec"]
    return out


def _repaired(terms, which, target):
    vecs = []
    for i, t in enumerate(terms):
        v = t["vec"]
        if i in which:
            v = v.clone()
            v[target] = v.max()
        vecs.append({"vec": v})
    return _product(vecs)


def _log_gap(vec, a, b) -> float:
    import math
    tiny = 1e-30
    return math.log(max(float(vec[a]), tiny)) - math.log(max(float(vec[b]), tiny))


def _class_origin(head, target_label, pred_label, sentence, member) -> str:
    """Why class evidence favoured another object (lexical rules, fixed order)."""
    if head in _PLACE_HEADS:
        return "place_word_head"
    if _shares_word(head, target_label):
        # The head names the target's class: a matching problem, not a parse error
        return "near_synonym_labels" if member else "head_label_mismatch"
    if set(_words(target_label)) & set(_words(sentence)):
        return "wrong_head"
    return "synonym_not_label"


def _colour_origin(colour, head, sentence) -> str:
    words = str(sentence or "").lower().replace(",", " ").replace(".", " ").split()
    if colour not in words:
        return "colour_not_stated"
    head_words = set(_words(head))
    for i, w in enumerate(words[:-1]):
        nxt = words[i + 1]
        if w == colour and nxt not in _COLOUR_WORDS and _singular(nxt) not in head_words \
                and nxt not in ("one", "colored", "coloured", "and", "with"):
            return "colour_misattached"
    return "colour_encoder"


def _condition_origin(name, meta, sentence, scene_labels) -> str:
    base = name.split("|")[0]
    if base not in stated_relations(sentence):
        return "condition_not_stated"
    if base in VIEW_DEPENDENT:
        return "observer_frame_stated" if frame_stated(sentence) else "observer_frame"
    labels = {str(l).lower() for l in scene_labels}
    for anchor in meta.get("anchors") or []:
        if anchor and not any(_shares_word(anchor, l) for l in labels):
            return "anchor_not_in_scene"
    if (meta.get("multiplicity") or 0) >= 2:
        return "ambiguous_anchor"
    if meta.get("negated"):
        return "negation"
    if meta.get("ranked"):
        return "superlative"
    return "encoder_geometry"


def _cause(evidence, origin, **extra):
    component, phrase = ORIGINS[origin]
    return {"evidence": evidence, "origin": origin, "component": component,
            "cause": f"{EVIDENCE[evidence]}: {phrase}", **extra}


def attribute_unscored(outcome: str | None) -> dict:
    """Cause of a failure whose program never ran (no program / execution error)."""
    if outcome == "execution_error":
        return _cause("execution_error", "execution_error")
    origin = "no_json" if outcome in (None, "no_json") else "invalid_tree"
    return _cause("no_program", origin, outcome=outcome)


def attribute(*, target, pred, labels, score, top, rel_meta, program=None,
              sentence="", scene_labels=None, color_mode="product",
              predict=None) -> dict:
    """One cause for one failure, by counterfactual repair of the score terms.

    ``top`` and ``rel_meta`` are as for :func:`classify`; ``rel_meta`` entries
    may also carry ``anchors`` (anchor categories) and ``ranked``. ``predict``
    maps a score vector to the predicted index (default: the evaluator's
    top-k tie-break). See the comment block above for the rules.
    """
    if predict is None:
        from grounding.resolution.ranking import predicted_index as predict
    scene_labels = labels if scene_labels is None else scene_labels
    cat = next((f for f in top if f["kind"] == "cat"), None)
    head = (program or {}).get("category") if cat is None else cat["name"]
    if cat is None:
        return _cause("no_class_evidence", "place_word_head", head=head,
                      decisive=[], rebuilt_ok=True)

    member = membership(cat["vec"])
    terms = [{"evidence": "class", "name": head,
              "vec": torch.minimum(torch.ones_like(cat["vec"]), cat["vec"])}]
    colour = next((f for f in top if f["kind"] == "color"), None)
    if colour is not None:
        vec = colour["vec"]
        if color_mode != "product":
            # min mode folds colour into the class term
            terms[0]["vec"] = torch.minimum(terms[0]["vec"], vec)
        else:
            terms.append({"evidence": "colour", "name": colour["name"], "vec": vec})
    rels = [f for f in top if f["kind"] == "rel"]
    for f, meta in zip(rels, list(rel_meta) + [{}] * (len(rels) - len(rel_meta))):
        terms.append({"evidence": "condition", "name": f["name"], "vec": f["vec"],
                      "meta": meta})

    rebuilt = _product(terms)
    rebuilt_ok = bool(torch.allclose(rebuilt, score.to(rebuilt.dtype),
                                     rtol=1e-4, atol=1e-12))
    base = {"head": head, "target_label": labels[target], "pred_label": labels[pred],
            "target_membership": round(float(member[target]), 4),
            "rebuilt_ok": rebuilt_ok}

    decisive = [i for i in range(len(terms))
                if float(terms[i]["vec"][target]) < float(terms[i]["vec"].max())
                and _wins(_repaired(terms, {i}, target), target, predict)]
    deficits = {i: _log_gap(terms[i]["vec"], pred, target) for i in range(len(terms))}
    detail = {**base,
              "decisive": [terms[i]["name"] if terms[i]["evidence"] == "condition"
                           else terms[i]["evidence"] for i in decisive],
              "terms": [{"evidence": t["evidence"], "name": t["name"],
                         "target": round(float(t["vec"][target]), 6),
                         "winner": round(float(t["vec"][pred]), 6),
                         "best": round(float(t["vec"].max()), 6)} for t in terms]}

    def condition_cause(i, evidence=None):
        t = terms[i]
        if t["evidence"] == "colour":
            return _cause("colour", _colour_origin(t["name"], head, sentence),
                          term=t["name"], **detail)
        return _cause(evidence or "condition",
                      _condition_origin(t["name"], t.get("meta") or {}, sentence,
                                        scene_labels),
                      term=t["name"], **detail)

    if 0 in decisive:
        return _cause("class", _class_origin(head, labels[target], labels[pred],
                                             sentence,
                                             float(member[target]) >= MEMBER_THRESH),
                      term=head, **detail)
    if decisive:
        i = max(decisive, key=lambda j: (deficits[j], -j))
        return condition_cause(i)

    tie = _prefers(float(score[target]), float(score[pred])) == "neutral"
    below = {i for i, t in enumerate(terms)
             if float(t["vec"][target]) < float(t["vec"].max())}
    if not tie and below and _wins(_repaired(terms, below, target), target, predict):
        return _cause("combined",
                      "class_and_conditions" if 0 in below else "several_conditions",
                      terms_below=[terms[i]["name"] for i in sorted(below)], **detail)
    if tie:
        if len(terms) == 1:
            dropped = dropped_tree_cues(sentence, program)
            return _cause("tie", "dropped_cue" if dropped else "no_cue",
                          dropped_cues=dropped, **detail)
        return _cause("tie", "equal_conditions", **detail)
    return _cause("unexplained", "unexplained", **detail)


def cause_table(attributions, n_rows: int) -> list[dict]:
    """Counts per (evidence, origin), largest first, with shares."""
    from collections import Counter
    counts = Counter((a["evidence"], a["origin"]) for a in attributions)
    n_fail = len(attributions)
    rows = []
    for (evidence, origin), n in counts.most_common():
        rows.append({"evidence": evidence, "origin": origin,
                     "component": ORIGINS[origin][0],
                     "cause": f"{EVIDENCE[evidence]}: {ORIGINS[origin][1]}",
                     "n": n, "pct_of_failures": round(100 * n / n_fail, 2) if n_fail else 0.0,
                     "pct_of_rows": round(100 * n / n_rows, 2) if n_rows else 0.0})
    return rows
