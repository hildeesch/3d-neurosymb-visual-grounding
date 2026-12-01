"""ScanNet's own label normalisation, applied before head-to-label matching.

Nr3D's object labels are ScanNet's raw annotation labels ("books", "kitchen
cabinets", "doors"). ScanNet ships ``scannetv2-labels.combined.tsv``, which maps
every raw label to cleaned class sets; its ``category`` column singularises
("books" -> "book"). Matching the parser's head against these cleaned names
removes the plural/singular gaps that CLIP at a high logit scale turns into
large score differences, without any hand-written rules.

The column is chosen by GROUNDING_CATEGORY_LABELS:
  category    ScanNet's cleaned raw categories (default)
  raw         no mapping: the raw labels, as LaSP uses them
  <column>    any other column of the file, e.g. nyu40class (coarser)

The mapping is applied to BOTH sides, so the classes compared are the same:
every object's label, and the head or anchor word when it is itself a raw
label. Words the file doesn't list pass through unchanged.
"""

from __future__ import annotations

import csv
import os
from functools import lru_cache
from pathlib import Path

from grounding.paths import SCANNET_LABEL_MAP

__all__ = ["LABEL_COLUMN", "current_column", "label_mapping", "map_label",
           "map_labels", "with_mapped_labels"]

LABEL_COLUMN = os.environ.get("GROUNDING_CATEGORY_LABELS", "category")


def _key(label) -> str:
    return " ".join(str(label).strip().lower().split())


def current_column() -> str:
    """The column in effect (read at call time, so tests can override it)."""
    return LABEL_COLUMN


def label_mapping(column: str | None = None, path: Path | None = None) -> dict:
    """raw label -> mapped label, or {} when the column is ``raw``."""
    return _load(column or current_column(), Path(path or SCANNET_LABEL_MAP))


@lru_cache(maxsize=8)
def _load(column: str, path: Path) -> dict:
    if column == "raw":
        return {}
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"ScanNet label map not found at {path}. Put scannetv2-labels.combined.tsv "
            "there, or set GROUNDING_CATEGORY_LABELS=raw to match raw labels.")
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if "raw_category" not in reader.fieldnames or column not in reader.fieldnames:
            raise ValueError(f"{path} has no 'raw_category' and {column!r} columns; "
                             f"columns are {reader.fieldnames}")
        mapping = {}
        for row in reader:
            raw, mapped = _key(row["raw_category"]), _key(row[column])
            if raw and mapped:
                mapping[raw] = mapped
    return mapping


def map_label(label, column: str | None = None) -> str:
    """The mapped class for one label; unlisted labels pass through (normalised)."""
    column = column or current_column()
    if column == "raw":
        return str(label)
    key = _key(label)
    return label_mapping(column).get(key, key)


def map_labels(labels, column: str | None = None) -> list:
    return [map_label(label, column) for label in labels]


def with_mapped_labels(scan_data: dict, column: str | None = None) -> dict:
    """A shallow copy of a scene whose ``inst_labels`` are mapped."""
    column = column or current_column()
    if column == "raw" or "inst_labels" not in scan_data:
        return scan_data
    return {**scan_data, "inst_labels": map_labels(scan_data["inst_labels"], column)}
