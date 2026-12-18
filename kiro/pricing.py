# -*- coding: utf-8 -*-
"""Model pricing estimation for Kiro Gateway telemetry.

Loads pricing rules from an optional external catalog file (`PRICING_CATALOG_FILE`,
matching `h2-workflow/catalog.json`'s `pricing` schema) and falls back to the
built-in default rules below so standalone gateway deployments work offline.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
from typing import Any, Optional

_EFFORT_SUFFIX_RE = re.compile(r"(?:-(?:l|m|h|xh|low|medium|high|xhigh)|:(?:low|medium|high|xhigh))$")

DEFAULT_PRICING_RULES: tuple[dict[str, Any], ...] = (
    {"match": "opus-5.5|opus-5-5", "matchType": "substring", "input": 4.0, "output": 20.0, "cacheRead": 0.2, "cacheWrite": 5.0},
    {"match": "opus", "matchType": "substring", "input": 5.0, "output": 25.0, "cacheRead": 0.5, "cacheWrite": 6.25},
    {"match": "sonnet-5.5|sonnet-5-5", "matchType": "substring", "input": 2.0, "output": 10.0, "cacheRead": 0.1, "cacheWrite": 2.5},
    {"match": "sonnet-5", "matchType": "substring", "input": 2.0, "output": 10.0, "cacheRead": 0.2, "cacheWrite": 2.5},
    {"match": "sonnet", "matchType": "substring", "input": 3.0, "output": 15.0, "cacheRead": 0.3, "cacheWrite": 3.75},
    {"match": "haiku", "matchType": "substring", "input": 0.8, "output": 4.0, "cacheRead": 0.08, "cacheWrite": 1.0},
    {"match": "gpt-5|gpt-6", "matchType": "substring", "input": 2.0, "output": 10.0, "cacheRead": 0.2, "cacheWrite": 0.0},
    {"match": "^gemini-4-hydrogen$", "matchType": "baseRegex", "input": 1.5, "output": 7.5, "cacheRead": 0.075, "cacheWrite": 0.0},
    {"match": "^gemini-4-(?:argon|carbon|neon)$|^gemini-pro-orchestrator(?:$|[-@])", "matchType": "baseRegex", "input": 2.0, "output": 10.0, "cacheRead": 0.1, "cacheWrite": 0.0},
    {"match": "^gemini-3\\.(?:8|7|6)-flash$", "matchType": "baseRegex", "input": 0.75, "output": 3.75, "cacheRead": 0.075, "cacheWrite": 0.75},
    {"match": "^gemini-3\\.5-flash$", "matchType": "baseRegex", "input": 1.5, "output": 9.0, "cacheRead": 0.15, "cacheWrite": 1.5},
    {"match": "^gemini-3\\.1-pro", "matchType": "baseRegex", "input": 2.0, "output": 12.0, "cacheRead": 0.2, "cacheWrite": 2.0},
)

_CACHE: dict[str, tuple[int, list[dict[str, Any]]]] = {}


def load_pricing_rules(catalog_file: Optional[str] = None) -> list[dict[str, Any]]:
    """Load pricing rules from a catalog JSON file, falling back to built-in defaults.

    Args:
        catalog_file: Optional path to a catalog JSON file containing a `pricing` list.
            Defaults to the `PRICING_CATALOG_FILE` environment variable when unset.

    Returns:
        List of pricing rule dictionaries.
    """
    raw_path = catalog_file if catalog_file is not None else os.getenv("PRICING_CATALOG_FILE", "").strip()
    if raw_path:
        path = pathlib.Path(raw_path).expanduser()
        try:
            mtime_ns = path.stat().st_mtime_ns
            cached = _CACHE.get(str(path))
            if cached and cached[0] == mtime_ns:
                return cached[1]
            parsed = json.loads(path.read_text(encoding="utf-8"))
            rules = parsed.get("pricing") if isinstance(parsed, dict) else None
            if isinstance(rules, list):
                valid = [r for r in rules if isinstance(r, dict)]
                _CACHE[str(path)] = (mtime_ns, valid)
                return valid
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            pass
    return list(DEFAULT_PRICING_RULES)


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read: int = 0,
    cache_write: int = 0,
    catalog_file: Optional[str] = None,
) -> float:
    """Estimate request cost in USD from token counts using catalog list pricing.

    Args:
        model: Model name with or without provider prefix (e.g. ``claude-opus-5.5``).
        input_tokens: Number of prompt/input tokens.
        output_tokens: Number of completion/output tokens.
        cache_read: Number of cached input tokens read.
        cache_write: Number of cached input tokens created.
        catalog_file: Optional catalog JSON path overriding `PRICING_CATALOG_FILE`.

    Returns:
        Estimated USD cost rounded to 8 decimal places, or ``0.0`` if unpriced.
    """
    in_tok = max(0, int(input_tokens or 0))
    out_tok = max(0, int(output_tokens or 0))
    cr_tok = max(0, int(cache_read or 0))
    cw_tok = max(0, int(cache_write or 0))
    if in_tok == 0 and out_tok == 0 and cr_tok == 0 and cw_tok == 0:
        return 0.0

    m = (model or "").lower()
    base = _EFFORT_SUFFIX_RE.sub("", m.rsplit("/", 1)[-1])

    for rule in load_pricing_rules(catalog_file):
        pattern = str(rule.get("match") or "")
        match_type = rule.get("matchType") or "substring"
        matched = False
        if match_type == "substring":
            matched = any(tok and tok in m for tok in pattern.lower().split("|"))
        elif match_type == "baseRegex":
            try:
                matched = bool(re.match(pattern, base, re.IGNORECASE))
            except re.error:
                continue
        if matched:
            try:
                cost = (
                    in_tok * float(rule.get("input", 0.0))
                    + out_tok * float(rule.get("output", 0.0))
                    + cr_tok * float(rule.get("cacheRead", 0.0))
                    + cw_tok * float(rule.get("cacheWrite", 0.0))
                ) / 1_000_000.0
            except (TypeError, ValueError):
                continue
            return round(cost, 8)
    return 0.0
