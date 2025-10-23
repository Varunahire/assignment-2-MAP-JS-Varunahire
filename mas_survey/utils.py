# mas_survey/utils.py
# -*- coding: utf-8 -*-

"""
Utility helpers for the MAS assignment.

Key additions:
- load_questions_json(path): robustly loads dev/test JSON that may be
  shaped as {"root": {...}}, {"root": [...]}, plain {...} or plain [...]
  and normalizes to a list of dicts with fields:
    {"question": str, "distribution": dict, "supports": list}
- json_dumps_compact: compact JSON suitable for CSV cells
- normalize_dist: safety normalization for probability maps
"""

from __future__ import annotations
import json
from typing import Any, Dict, List


def json_dumps_compact(obj: Any) -> str:
    """Compact JSON (no spaces) — good for single CSV cells."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def normalize_dist(dist: Dict[str, float]) -> Dict[str, float]:
    """
    Ensure non-negative probs that sum to 1 (fallback to uniform if needed).
    Keys are preserved as strings (Kaggle expects strings in CSV).
    """
    if not dist:
        return dist

    # clamp negatives, coerce to float
    fixed = {str(k): float(v) if v is not None else 0.0 for k, v in dist.items()}
    total = sum(max(0.0, v) for v in fixed.values())
    if total <= 0.0:
        # uniform fallback
        n = len(fixed)
        return {k: 1.0 / n for k in fixed}
    return {k: max(0.0, v) / total for k, v in fixed.items()}


def _entry_from_pair(qtext: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    payload = payload or {}
    return {
        "question": payload.get("question") or qtext,
        "distribution": payload.get("distribution", {}),
        "supports": payload.get("supports", []),
    }


def load_questions_json(path: str) -> List[Dict[str, Any]]:
    """
    Load questions in a schema-agnostic way and normalize to:
      [{"question": str, "distribution": dict, "supports": list}, ...]
    Accepts:
      - {"root": {...}}  (dict keyed by question)
      - {"root": [...]}
      - {...}            (dict keyed by question)
      - [...]
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # unwrap {"root": ...} if present
    if isinstance(data, dict) and "root" in data:
        data = data["root"]

    # Case A: dict keyed by question text
    if isinstance(data, dict):
        out: List[Dict[str, Any]] = []
        for qtext, payload in data.items():
            out.append(_entry_from_pair(qtext, payload if isinstance(payload, dict) else {}))
        return out

    # Case B: list of entries (or odd list items)
    if isinstance(data, list):
        out: List[Dict[str, Any]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            if "question" in item:
                out.append({
                    "question": item.get("question", ""),
                    "distribution": item.get("distribution", {}),
                    "supports": item.get("supports", []),
                })
                continue
            # Sometimes people store as { "<q>": { ... } } inside the list
            if len(item) == 1:
                qtext, payload = next(iter(item.items()))
                out.append(_entry_from_pair(str(qtext), payload if isinstance(payload, dict) else {}))
        return out

    raise ValueError(f"Unexpected questions schema in {path!r}: {type(data)}")
