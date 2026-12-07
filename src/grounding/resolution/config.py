"""One definition of resolver settings recorded by experiment scripts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import json
import sys

__all__ = ["BASELINE_RESOLVER", "COLOR_MODES", "COMBINE_MODES", "CONTROL_FLAGS",
           "FROZEN_RESOLVER", "NORM_MODES", "add_resolver_flags",
           "ResolverConfig", "DEFAULT_RESOLVER", "resolver_metadata",
           "resolver_from_args", "resolver_suffix", "shared_resolver",
           "load_norm_overrides", "overrides_tuple", "RANKED_SUFFIX",
           "CATEGORY_SCALE", "load_category_scale", "temper_category"]


BASELINE_RESOLVER = {"norm_mode": "softmax", "combine": "sum",
                     "use_rank": False}

# Target configuration for new runs. Recorded results retain their own settings.
FROZEN_RESOLVER = {
    "norm_mode": "zscore_sigmoid", "combine": "sum", "color_mode": "product",
    "use_rank": True, "ordinal_tau": 1.0,
}

NORM_MODES = ("softmax", "zscore", "zscore_sigmoid")
COMBINE_MODES = ("sum", "max")
COLOR_MODES = ("min", "product")

#: Flag defaults for the diagnostics that run against LaSP's arithmetic. LaSP
#: has no colour factor, so colour takes the retained product.
CONTROL_FLAGS = {**BASELINE_RESOLVER, "color_mode": FROZEN_RESOLVER["color_mode"]}


#: Override key of a relation that carries a rank in the program ("near|ranked"),
#: so a superlative can be mapped apart from its plain relation.
RANKED_SUFFIX = "|ranked"

#: CLIP logit scale the category features are built at (LaSP's 100, i.e. CLIP
#: temperature 0.01). ``ResolverConfig.category_scale`` re-scores them at
#: another scale when the executor runs.
CATEGORY_SCALE = 100.0


@dataclass(frozen=True)
class ResolverConfig:
    """Numerical settings for one resolver run, including recursive anchors.

    ``norm_overrides`` maps single relations to their own normalisation, as
    sorted ``(key, norm_mode)`` pairs (hashable, so a config stays a cache key).
    A key is a relation name ("near") or a relation name plus ``|ranked`` for
    that relation when the program gives it a rank. Every other relation uses
    ``norm_mode``. Empty (the default) is the shipped resolver exactly.
    """

    norm_mode: str = FROZEN_RESOLVER["norm_mode"]
    combine: str = FROZEN_RESOLVER["combine"]
    color_mode: str = FROZEN_RESOLVER["color_mode"]
    use_rank: bool = FROZEN_RESOLVER["use_rank"]
    ordinal_tau: float = FROZEN_RESOLVER["ordinal_tau"]
    norm_overrides: tuple = ()
    #: CLIP logit scale of the category term (the inverse softmax temperature
    #: of head-to-label matching). The features are built at CATEGORY_SCALE;
    #: another value re-scores them here (see temper_category).
    category_scale: float = CATEGORY_SCALE

    def __post_init__(self):
        object.__setattr__(self, "norm_overrides",
                           overrides_tuple(self.norm_overrides))
        for key, mode in self.norm_overrides:
            if mode not in NORM_MODES:
                raise ValueError(f"norm override {key!r}: {mode!r}")
        if self.norm_mode not in NORM_MODES:
            raise ValueError(self.norm_mode)
        if self.combine not in COMBINE_MODES:
            raise ValueError(self.combine)
        if self.color_mode not in COLOR_MODES:
            raise ValueError(self.color_mode)
        if not float(self.category_scale) > 0:
            raise ValueError(f"category_scale must be positive, got {self.category_scale}")
        object.__setattr__(self, "category_scale", float(self.category_scale))
        if not self.ordinal_tau > 0:
            raise ValueError(f"ordinal_tau must be positive, got {self.ordinal_tau}")

    def updated(self, **changes):
        return replace(self, **changes)

    def norm_for(self, name: str, ranked: bool = False) -> str:
        """The normalisation of one relation: its override, else ``norm_mode``."""
        if self.norm_overrides:
            table = dict(self.norm_overrides)
            if ranked and name + RANKED_SUFFIX in table:
                return table[name + RANKED_SUFFIX]
            if name in table:
                return table[name]
        return self.norm_mode


def overrides_tuple(overrides) -> tuple:
    """``{key: mode}`` or pairs -> sorted tuple of pairs (the stored form)."""
    if not overrides:
        return ()
    items = overrides.items() if isinstance(overrides, dict) else overrides
    return tuple(sorted((str(k), str(v)) for k, v in items))


def load_norm_overrides(value: str | None) -> tuple:
    """Overrides from a ``--norm_overrides`` value: inline JSON or a JSON file.

    A file may be the mapping itself or a selection record with the mapping
    under ``"norm_overrides"`` (what experiments/executor/mapping_search.py
    writes).
    """
    if not value:
        return ()
    text = value.strip()
    if not text.startswith("{"):
        from pathlib import Path
        text = Path(value).read_text()
    data = json.loads(text)
    if isinstance(data, dict) and "norm_overrides" in data:
        data = data["norm_overrides"]
    return overrides_tuple(data)


def load_category_scale(value: str | None) -> float | None:
    """``category_scale`` of a selection record (mapping_search.py), else None.

    ``value`` is what ``--norm_overrides`` was given: a JSON file or inline JSON.
    """
    if not value:
        return None
    text = value.strip()
    if not text.startswith("{"):
        from pathlib import Path
        text = Path(value).read_text()
    data = json.loads(text)
    scale = data.get("category_scale") if isinstance(data, dict) else None
    return None if scale is None else float(scale)


def temper_category(scores, scale: float, built_at: float = CATEGORY_SCALE):
    """Category scores built at logit scale ``built_at``, re-scored at ``scale``.

    A category score is a softmax over the scene's objects of
    ``built_at * cos(head, label)``. Divided by its peak it is
    ``exp(built_at * (cos - cos_max))``, so the same score at scale ``s`` is the
    peak-normalised score to the power ``s / built_at``: exact, no features
    rebuilt. At ``scale == built_at`` the scores are returned untouched (LaSP's
    own sum-normalised scores included).
    """
    if float(scale) == float(built_at):
        return scores
    import torch
    peak = scores.max().clamp_min(torch.finfo(scores.dtype).tiny)
    return (scores / peak).clamp(0, 1) ** (float(scale) / float(built_at))


DEFAULT_RESOLVER = ResolverConfig()


def resolver_metadata(config=DEFAULT_RESOLVER, **metadata) -> dict:
    """Serialize the settings used for a run, preserving the result schema."""
    values = {**metadata, **asdict(config)}
    values["norm_overrides"] = dict(config.norm_overrides)
    values["baseline_resolver_arithmetic"] = all(
        values[key] == value for key, value in BASELINE_RESOLVER.items())
    return values


def resolver_suffix(config: dict) -> str:
    """Filename suffix for the differences from baseline resolver arithmetic."""
    if isinstance(config, ResolverConfig):
        config = resolver_metadata(config)
    if config["baseline_resolver_arithmetic"]:
        return ""
    changed = [
        config["norm_mode"] if config["norm_mode"] != BASELINE_RESOLVER["norm_mode"] else None,
        config["combine"] if config["combine"] != BASELINE_RESOLVER["combine"] else None,
        "rank" if config["use_rank"] else None,
    ]
    return "_" + "_".join(part for part in changed if part)


def add_resolver_flags(parser, defaults):
    """Add --norm-mode, --combine, --color-mode and --use-rank/--no-use-rank."""
    parser.add_argument("--norm-mode", dest="norm_mode", choices=NORM_MODES,
                        default=defaults["norm_mode"],
                        help="per-condition normalisation")
    parser.add_argument("--combine", choices=COMBINE_MODES,
                        default=defaults["combine"], help="anchor binding")
    parser.add_argument("--color-mode", dest="color_mode", choices=COLOR_MODES,
                        default=defaults["color_mode"],
                        help="how colour combines with the category term")
    parser.add_argument("--use-rank", dest="use_rank", action="store_true",
                        default=defaults["use_rank"],
                        help="honour a relation's rank")
    parser.add_argument("--no-use-rank", dest="use_rank", action="store_false",
                        help="ignore ranks")
    return parser


def resolver_from_args(args) -> ResolverConfig:
    """Build settings from CLI flags without changing another run's state."""
    return ResolverConfig(norm_mode=args.norm_mode, combine=args.combine,
                          color_mode=args.color_mode, use_rank=args.use_rank,
                          ordinal_tau=(DEFAULT_RESOLVER.ordinal_tau
                                       if getattr(args, "ordinal_tau", None) is None
                                       else args.ordinal_tau))


def shared_resolver(configs: dict, hint: str) -> dict:
    """The one resolver configuration every named run recorded, or exit."""
    signatures = {json.dumps(c, sort_keys=True) for c in configs.values()}
    if len(signatures) != 1 or None in configs.values():
        sys.exit("runs were scored under different resolver configurations, or "
                 f"one records none: {json.dumps(configs, indent=1)}\n  {hint}")
    return next(iter(configs.values()))
