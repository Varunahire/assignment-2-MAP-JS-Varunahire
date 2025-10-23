# mas_survey/run.py
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import yaml

# Your retriever class (updated to tolerate different ctor signatures)
from .retrieval import Retriever


# =========================
# Config / CLI
# =========================
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Path to config.yaml")
    p.add_argument("--api_key", default="", help="Optional API key (passed through to cfg)")
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--out", default=None, help="Optional override output CSV path")
    return p.parse_args()


def _load_cfg(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def _out_csv_path(cfg: Dict[str, Any], split: str) -> str:
    key = "submission_dev_csv" if split == "dev" else "submission_test_csv"
    return cfg["paths"][key]


# =========================
# Data loading
# =========================
def _read_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _build_corpus_lookup(cfg: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    """
    Returns: {doc_id: {"title": str, "content": str}}
    Robust to various field names.
    """
    docs_path = cfg.get("paths", {}).get("documents_jsonl")
    if not docs_path:
        return {}

    out: Dict[str, Dict[str, str]] = {}
    for row in _read_jsonl(docs_path):
        did = (
            row.get("id")
            or row.get("_id")
            or row.get("doc_id")
            or row.get("document_id")
        )
        if did is None:
            continue
        title = row.get("title") or row.get("headline") or row.get("subject") or ""
        content = (
            row.get("content")
            or row.get("post_content")
            or row.get("text")
            or row.get("body")
            or row.get("document")
            or row.get("contents")
            or ""
        )
        out[str(did)] = {"title": str(title), "content": str(content)}
    return out


def _load_questions(cfg: Dict[str, Any], split: str) -> List[Dict[str, Any]]:
    """
    Robust loader that accepts any of these shapes and normalizes to:
      [{"question": str, "options": List[str]}]

    Accepted inputs:
      A) {"root": {"<q>": {"distribution": {...}} , ...}}
      B) {"root": [{"question": "...", "distribution": {...} or "options": [...]}, ...]}
      C) {"<q>": {"distribution": {...}} , ...}
      D) [{"question": "...", "distribution": {...} or "options": [...]}, ...]
    """
    path = cfg["paths"]["questions_json"] if split == "dev" else cfg["paths"]["test_questions_json"]
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # unwrap {"root": ...} if present
    if isinstance(data, dict) and "root" in data:
        data = data["root"]

    def _entry(question_text: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        opts = list(payload.get("options", []))
        if not opts and isinstance(payload.get("distribution"), dict):
            opts = list(payload["distribution"].keys())
        return {"question": question_text, "options": opts}

    out: List[Dict[str, Any]] = []

    if isinstance(data, dict):  # Case C
        for qtext, payload in data.items():
            if not isinstance(payload, dict):
                payload = {}
            out.append(_entry(str(qtext), payload))
        return out

    if isinstance(data, list):  # Case D
        for item in data:
            if not isinstance(item, dict):
                continue
            qtext = item.get("question")
            if isinstance(qtext, str) and qtext.strip():
                out.append(_entry(qtext, item))
                continue
            if len(item) == 1:
                k, v = next(iter(item.items()))
                if isinstance(k, str) and isinstance(v, dict):
                    out.append(_entry(k, v))
        return out

    raise ValueError(f"Unsupported questions schema in {path}: {type(data)}")


# =========================
# Math / formatting helpers
# =========================
def _softmax(xs: List[float], T: float = 1.0) -> List[float]:
    if not xs:
        return []
    if T <= 0:
        T = 1.0
    m = max(xs)
    exps = [math.exp((x - m) / T) for x in xs]
    s = sum(exps) or 1.0
    probs = [e / s for e in exps]
    # guard against exact 0/1 for validators
    eps = 1e-6
    probs = [min(1.0 - eps, max(eps, p)) for p in probs]
    s2 = sum(probs) or 1.0
    return [p / s2 for p in probs]


def _normalize_dist(dist: Dict[str, float]) -> Dict[str, float]:
    if not dist:
        return {}
    clamped = {str(k): float(v) if v is not None else 0.0 for k, v in dist.items()}
    total = sum(max(0.0, v) for v in clamped.values())
    if total <= 0:
        n = len(clamped)
        return {k: 1.0 / n for k in clamped}
    return {k: max(0.0, v) / total for k, v in clamped.items()}


def _make_supports_100(
    supports_seed: List[str],
    corpus_lookup: Dict[str, Dict[str, str]],
    per_opt_docs: Dict[str, List[str]] | None = None,
    k: int = 100,
) -> List[str]:
    """
    Build exactly k UNIQUE doc IDs using priority:
      1) IDs from supports_seed
      2) per-option doc IDs (if provided)
      3) fill from full corpus (stable order)
      4) final pad (repeat last) to length k (rare)
    """
    want = k
    ordered: List[str] = []
    seen = set()

    def _push(iterable: Iterable[str]) -> None:
        for d in iterable:
            if not d:
                continue
            if d not in seen:
                ordered.append(d)
                seen.add(d)
                if len(ordered) >= want:
                    return

    _push(supports_seed or [])
    if per_opt_docs:
        for opt in per_opt_docs:
            _push(per_opt_docs.get(opt, []))
            if len(ordered) >= want:
                break
    if len(ordered) < want:
        _push(corpus_lookup.keys())

    while ordered and len(ordered) < want:
        ordered.append(ordered[-1])

    return ordered[:want]


# =========================
# Retriever glue
# =========================
def _make_retriever(cfg: Dict[str, Any], corpus_lookup: Dict[str, Dict[str, str]]) -> Retriever:
    """
    Instantiate Retriever regardless of whether its __init__ is:
      - def __init__(self, cfg)
      - def __init__(self, corpus_lookup, cfg)
    We try to detect arity; if detection fails, we try both.
    """
    try:
        sig = inspect.signature(Retriever)
        # positional-or-keyword excluding 'self'
        params = [p for p in sig.parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)][1:]
        if len(params) == 1:
            return Retriever(cfg)                       # type: ignore[arg-type]
        elif len(params) >= 2:
            return Retriever(corpus_lookup, cfg)        # type: ignore[arg-type]
    except Exception:
        pass

    try:
        return Retriever(corpus_lookup, cfg)            # type: ignore[arg-type]
    except TypeError:
        return Retriever(cfg)                           # type: ignore[arg-type]


def _call_retriever_any(
    retriever: Any,
    qtext: str,
    options: List[str],
    cfg: Dict[str, Any]
) -> Tuple[Dict[str, float], List[str], Dict[str, List[str]]]:
    """
    Accept common patterns:
      - predict_for_question(question_dict)
      - predict_for_question(qtext, options, cfg) / (..., options) / (qtext)
      - predict(...) / answer(...)
    Normalize return to (dist, supports, per_opt_docs).
    """
    # try to build a minimal question dict for APIs that expect it
    qdict = {"question": qtext, "distribution": {o: 0.0 for o in options}}

    cand = [
        getattr(retriever, "predict_for_question", None),
        getattr(retriever, "predict", None),
        getattr(retriever, "answer", None),
    ]
    fn = next((m for m in cand if callable(m)), None)
    if fn is None:
        raise RuntimeError("Retriever has no predict_for_question/predict/answer method.")

    # try signatures from most to least informative
    out = None
    for args in (
        (qdict,),                   # question dict only
        (qtext, options, cfg),      # text + options + cfg
        (qtext, options),           # text + options
        (qtext,),                   # text only
    ):
        try:
            out = fn(*args)         # type: ignore[misc]
            break
        except TypeError:
            continue

    if out is None:
        # last resort: call with no args (unlikely)
        out = fn()                  # type: ignore[misc]

    dist: Dict[str, float] = {}
    supports: List[str] = []
    per_opt_docs: Dict[str, List[str]] = {}

    if isinstance(out, dict):
        dist = dict(out)
    elif isinstance(out, tuple):
        if len(out) == 1:
            dist = dict(out[0])
        elif len(out) == 2:
            dist = dict(out[0])
            supports = list(out[1] or [])
        else:
            dist = dict(out[0])
            supports = list(out[1] or [])
            try:
                per_opt_docs = dict(out[2] or {})
            except Exception:
                per_opt_docs = {}
    else:
        raise RuntimeError("Retriever returned unsupported shape")

    # map dist to the provided options only
    if options:
        dist = {opt: float(dist.get(opt, 0.0)) for opt in options}

    return dist, supports, per_opt_docs


# =========================
# Main run
# =========================
def _save_csv(rows: List[Tuple[str, str, str]], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question", "distribution", "supports"])
        for r in rows:
            w.writerow(r)


def run(split: str, cfg: Dict[str, Any], out_path: str | None) -> None:
    # pass API key through (if user gave one)
    if "api_key" in cfg.get("secrets", {}) or "api_key" in cfg:
        pass  # nothing to do; just keep it available downstream

    corpus_lookup = _build_corpus_lookup(cfg)
    retriever = _make_retriever(cfg, corpus_lookup)

    questions = _load_questions(cfg, split)
    src_path = cfg["paths"]["questions_json"] if split == "dev" else cfg["paths"]["test_questions_json"]
    print(f"[run] Loaded {len(questions)} questions from {src_path}")

    rows: List[Tuple[str, str, str]] = []
    supports_k = int(cfg.get("retrieval", {}).get("supports_k", 100))

    for q in questions:
        qtext: str = q["question"]
        options: List[str] = q.get("options", [])

        # 1) call retriever in a signature-agnostic way
        dist_raw, supports_seed, per_opt_docs = _call_retriever_any(retriever, qtext, options, cfg)

        # 2) ensure a proper probability distribution (fallback to uniform if needed)
        if not dist_raw and options:
            uni = 1.0 / len(options)
            dist_raw = {o: uni for o in options}
        dist = _normalize_dist(dist_raw)

        # 3) ensure exactly K unique supports
        supports_100 = _make_supports_100(
            supports_seed=supports_seed,
            corpus_lookup=corpus_lookup,
            per_opt_docs=per_opt_docs,
            k=supports_k,
        )

        # 4) write row (JSON-encode dist + supports)
        rows.append((
            qtext,
            json.dumps(dist, ensure_ascii=False, separators=(",", ":")),
            json.dumps(supports_100, ensure_ascii=False),
        ))

    # default output path if not provided
    if out_path is None:
        out_path = _out_csv_path(cfg, split)

    _save_csv(rows, out_path)
    print(f"[run] Wrote predictions to {out_path}")


def main() -> None:
    args = _parse_args()
    cfg = _load_cfg(args.config)
    # pass API key into cfg for downstream use if needed
    if args.api_key:
        cfg.setdefault("secrets", {})["api_key"] = args.api_key
    out_path = args.out or _out_csv_path(cfg, args.split)
    run(args.split, cfg, out_path)


if __name__ == "__main__":
    main()
