"""Build scene features from an engine's vocabulary and category encoder.

Thesis wall, isolation and colour features use additional scene geometry.
Only concepts requested by the supplied programs are built; colour keys use
``color:<name>``. Cache contents therefore depend on the parse input."""

from __future__ import annotations

import os

import numpy as np
import torch

from grounding.representation.encoders.against_wall import AgainstTheWall
from grounding.representation.encoders.color import ColorConcept
from grounding.representation.encoders.isolation import Isolated
from grounding.representation.label_map import map_label
from grounding.representation.vocabulary import ROOM_CONCEPTS, Vocabulary

__all__ = ["build_scene_features", "CATEGORY_LOGIT_SCALE", "CATEGORY_NORM",
           "category_scores"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#: CLIP logit scale for head-to-label matching. LaSP uses 100; a smaller scale is
#: a softer softmax, so labels close to the head word (cabinet vs kitchen
#: cabinets) keep more evidence. GROUNDING_CATEGORY_LOGIT_SCALE overrides it.
CATEGORY_LOGIT_SCALE = float(os.environ.get("GROUNDING_CATEGORY_LOGIT_SCALE", 50.0))

#: How the category scores are normalised over the scene's objects:
#: "peak" divides by the highest score, so the best-matching label scores 1 and
#: the score reads as membership; "sum" keeps LaSP's softmax, which sums to 1.
#: GROUNDING_CATEGORY_NORM overrides it.
CATEGORY_NORM = os.environ.get("GROUNDING_CATEGORY_NORM", "peak")


def category_scores(category_concept, name, *, logit_scale=None, norm=None):
    """Category evidence for one head word over the scene's objects."""
    logit_scale = CATEGORY_LOGIT_SCALE if logit_scale is None else logit_scale
    norm = CATEGORY_NORM if norm is None else norm
    # The head goes through the same label map as the objects' labels
    scores = category_concept.forward(map_label(name), logit_scale=logit_scale)
    if norm == "peak":
        return scores / scores.max().clamp_min(torch.finfo(scores.dtype).tiny)
    if norm == "sum":
        return scores
    raise ValueError(f"unknown category norm {norm!r}")


def build_scene_features(scan_data, concept_names, *, vocabulary: Vocabulary,
                         category_concept):
    """``{concept_name: tensor}`` for one scene.

    ``scan_data``        the scene dict (pred_locs, inst_labels, obj_ids, ...)
    ``concept_names``    the names this scene's parses mention
    ``vocabulary``       name -> encoder class, plus arities
    ``category_concept`` the CLIP category encoder, already constructed by the
                         caller (it is vendor code and takes a label_type)
    """
    all_concepts = {}
    object_locations = torch.from_numpy(np.vstack(scan_data["pred_locs"])).to(DEVICE)
    room_points = None          # loaded once, only if a room concept needs it
    color_concept = None        # constructed once, only if a colour is asked for

    for concept_name in concept_names:
        if concept_name.startswith("color:"):
            if color_concept is None:
                color_concept = ColorConcept(scan_data["gt_colors"], scan_data["obj_ids"])
            all_concepts[concept_name] = color_concept.forward(concept_name[6:]).float()
            continue

        if concept_name not in vocabulary.names:
            # Retired viewpoint keys are not category names. Ignore them when
            # reading historical programs instead of embedding their literal text.
            if "@" in concept_name:
                continue
            all_concepts[concept_name] = category_scores(category_concept, concept_name)
            continue

        encoder = vocabulary.encoder_for(concept_name)

        if vocabulary.rel_num[concept_name] != 0:
            # A relation: the encoder needs only the object boxes.
            all_concepts[concept_name] = encoder(object_locations).forward().float()
            continue

        # --- unary concepts ---------------------------------------------
        if encoder is Isolated:
            # Isolation is judged against objects of the SAME category, so this
            # encoder needs the per-object labels the others do not.
            all_concepts[concept_name] = (
                Isolated(object_locations, None, category_concept.pred_class_list)
                .forward().float())
        elif concept_name in ROOM_CONCEPTS:
            if room_points is None:
                room_points = torch.from_numpy(scan_data["room_points"]).to(DEVICE)
            if encoder is AgainstTheWall:
                # The annotated wall boxes, not the room outline: the outline
                # cannot tell a wall from the object standing in front of it.
                all_concepts[concept_name] = (
                    AgainstTheWall(object_locations, room_points,
                                   wall_boxes=scan_data.get("wall_boxes"))
                    .forward().float())
            else:
                all_concepts[concept_name] = (
                    encoder(object_locations, room_points).forward().float())
        else:
            # Upstream's unary signature: boxes, and an optional convex hull.
            all_concepts[concept_name] = (
                encoder(object_locations, None).forward().float())

    return all_concepts
