"""Experiment configuration: a YAML file plus dotted-key overrides.

The schema is deliberately loose (a dict), validated at the point of use by each
plugin's constructor, so that new plugins can carry new keys without touching this
file. `load_config` resolves `extends:` so configs can inherit from one another.
"""
from __future__ import annotations

import copy
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml


def _deep_update(base: dict[str, Any], upd: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse_value(s: str) -> Any:
    """Values are parsed as YAML (a superset of JSON), so both `k=1.5` and
    `mechanisms=[{name: identity}, {name: gaussian_static, sigma: 0.05}]` work."""
    try:
        return yaml.safe_load(s)
    except Exception:
        return s


def apply_overrides(cfg: dict[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    """Apply `a.b.c=value` overrides; values are parsed as JSON when possible."""
    cfg = copy.deepcopy(cfg)
    for ov in overrides:
        if "=" not in ov:
            raise ValueError(f"override '{ov}' must look like key.sub=value")
        key, val = ov.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            if p.isdigit() and isinstance(node, list):
                node = node[int(p)]
            else:
                node = node.setdefault(p, {})
        last = parts[-1]
        if last.isdigit() and isinstance(node, list):
            node[int(last)] = _parse_value(val)
        else:
            node[last] = _parse_value(val)
    return cfg


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict[str, Any]:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    explicit_name = cfg.get("name")
    if "extends" in cfg:
        parent = load_config(path.parent / cfg.pop("extends"))
        cfg = _deep_update(parent, cfg)
    # a child config is its own experiment: never inherit the parent's name
    cfg["name"] = explicit_name or path.stem
    cfg = apply_overrides(cfg, overrides)
    return cfg
