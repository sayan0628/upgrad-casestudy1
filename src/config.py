"""Load and validate config/versions.yaml.

Everything tunable lives in that file: pipeline registry, model slugs, thresholds,
chunk sizes. Code never hard-codes these values.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "versions.yaml"

# UI dropdown labels. "Auto" is a routing mode, not a third model.
MODEL_CHOICES = ["Auto (router mode)", "Claude Sonnet 5.5", "Claude Haiku 5.5"]
MODEL_CHOICE_TO_KEY = {
    "Auto (router mode)": "auto",
    "Claude Sonnet 5.5": "sonnet",
    "Claude Haiku 5.5": "haiku",
}

# Keys that must be locked (not null) before a pipeline can run.
REQUIRED_LOCKED = {
    "v1": ["top_k_context", "similarity_cutoff", "confidence_threshold"],
    "v2": ["top_k_context", "bm25_top_n", "dense_top_n", "rrf_k", "fused_top_k",
           "confidence_threshold"],
}


class ConfigError(ValueError):
    """Raised when versions.yaml is missing a model, a value, or has an invalid shape."""


def _deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: Path | str = CONFIG_PATH, *, allow_null: bool = False,
                overrides: dict[str, Any] | None = None) -> dict:
    """Load the registry. `overrides` is used by sweeps to try values without editing the file."""
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    validate(cfg, allow_null=allow_null)
    return cfg


def validate(cfg: dict, *, allow_null: bool = False) -> None:
    models = cfg.get("models", {})
    for key in ("sonnet", "haiku"):
        if key not in models or not models[key].get("slug") or not models[key].get("label"):
            raise ConfigError(f"models.{key} must define label and slug")
    pipelines = cfg.get("pipelines", {})
    for name in ("v1", "v2"):
        if name not in pipelines:
            raise ConfigError(f"pipelines.{name} is missing")
        if allow_null:
            continue
        for key in REQUIRED_LOCKED[name]:
            if pipelines[name].get(key) is None:
                raise ConfigError(
                    f"pipelines.{name}.{key} is null. Run eval/sweep.py and lock it first.")
    if not allow_null:
        for key in ("low_margin_rerank", "low_margin_cosine"):
            if cfg.get("router", {}).get(key) is None:
                raise ConfigError(f"router.{key} is null")
        for name, spec in cfg.get("ablations", {}).items():
            thr = {**pipelines.get(spec["base"], {}), **spec.get("override", {})}.get("confidence_threshold")
            if thr is None:
                raise ConfigError(f"ablations.{name}.confidence_threshold is null")


def model_slug(cfg: dict, key: str) -> str:
    return cfg["models"][key]["slug"]


def model_label(cfg: dict, key: str) -> str:
    return cfg["models"][key]["label"]


@dataclass
class PipelineConfig:
    name: str
    retrieval: str                 # "dense" or "hybrid_rrf"
    rerank: bool
    top_k_context: int
    similarity_cutoff: float | None = None
    bm25_top_n: int | None = None
    dense_top_n: int | None = None
    rrf_k: int | None = None
    fused_top_k: int | None = None
    confidence_threshold: float | None = None
    conflict_detection: bool = True
    raw: dict = field(default_factory=dict)


def get_pipeline(cfg: dict, name: str) -> PipelineConfig:
    """Resolve a named pipeline. `name` may be v1, v2, or an ablation from `ablations`."""
    if name in cfg.get("ablations", {}):
        spec = cfg["ablations"][name]
        base = cfg["pipelines"][spec["base"]]
        merged = _deep_merge(base, spec.get("override", {}))
    elif name in cfg["pipelines"]:
        merged = cfg["pipelines"][name]
    else:
        raise ConfigError(f"unknown pipeline version: {name!r}")
    return PipelineConfig(
        name=name,
        retrieval=merged["retrieval"],
        rerank=bool(merged.get("rerank", False)),
        top_k_context=merged["top_k_context"],
        similarity_cutoff=merged.get("similarity_cutoff"),
        bm25_top_n=merged.get("bm25_top_n"),
        dense_top_n=merged.get("dense_top_n"),
        rrf_k=merged.get("rrf_k"),
        fused_top_k=merged.get("fused_top_k"),
        confidence_threshold=merged.get("confidence_threshold"),
        conflict_detection=bool(merged.get("conflict_detection", False)),
        raw=merged,
    )


def available_pipelines(cfg: dict) -> list[str]:
    return ["v1", "v2"]
