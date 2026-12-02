"""The 5 metrics from the proposal (Eq. 1-3 + JSON validity + schema compliance).

Match = same function name and same arguments. Key order is ignored, types are not
(5, "5" and 5.0 all differ).
  full_correct          MAIN (Eq. 2). Strict parse of the raw text, so broken JSON = wrong.
  full_correct_lenient  extra. Same match after fixing small JSON slips.
Tool acc, arg F1 and schema compliance use the lenient parse, so format errors and
content errors can be told apart (the proposal's "documented normalization").
"""
from __future__ import annotations

import json
import re

from .data import is_optional
from .parse import lenient_parse, strict_parse

# xLAM type -> accepted JSON value. Types we can't check (Callable, Any, ...) pass.
_TYPE_OK = {
    "str": lambda v: isinstance(v, str),
    "int": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "float": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),  # 5 is a fine float
    "bool": lambda v: isinstance(v, bool),
    "list": lambda v: isinstance(v, list),
    "tuple": lambda v: isinstance(v, list),  # JSON has no tuple
    "set": lambda v: isinstance(v, list),
    "dict": lambda v: isinstance(v, dict),
}


def _type_ok(value, declared) -> bool:
    m = re.match(r"\s*([A-Za-z]+)", str(declared or ""))
    check = _TYPE_OK.get(m.group(1).lower()) if m else None
    return check is None or check(value)


def schema_compliant(call: dict | None, tools: list[dict]) -> bool:
    """Function is in the tool list, every arg is in its schema with the right type,
    and no required arg is missing."""
    if call is None:
        return False
    tool = next((t for t in tools if t.get("name") == call["name"]), None)
    if tool is None:
        return False
    params = tool.get("parameters") or {}
    args = call["arguments"]
    for k, v in args.items():
        spec = params.get(k)
        if not isinstance(spec, dict):
            return False  # made-up parameter
        if v is None and is_optional(spec):
            continue
        if not _type_ok(v, spec.get("type")):
            return False
    return all(k in args for k, spec in params.items() if isinstance(spec, dict) and not is_optional(spec))


def _canon(v):
    # same value -> same string, key order ignored
    return json.dumps(v, sort_keys=True, ensure_ascii=False)


def arg_f1(pred: dict, gold: dict) -> float:
    """F1 over (param, value) pairs. Both empty counts as 1."""
    if not pred and not gold:
        return 1.0
    p = {(k, _canon(v)) for k, v in pred.items()}
    g = {(k, _canon(v)) for k, v in gold.items()}
    tp = len(p & g)
    fp, fn = len(p - g), len(g - p)
    return 2 * tp / (2 * tp + fp + fn)


def score_one(raw: str, gold: dict, tools: list[dict] | None = None) -> dict:
    """Score one raw output against the gold call. Pass tools to get schema compliance."""
    strict = strict_parse(raw)
    call, _ = lenient_parse(raw)
    tool_ok = call is not None and call["name"] == gold["name"]
    return {
        "json_valid": strict is not None,
        "parsed": call is not None,
        # MAIN (Eq. 2): malformed output counts as wrong
        "full_correct": strict is not None and strict["name"] == gold["name"]
        and _canon(strict["arguments"]) == _canon(gold["arguments"]),
        # extra: same match on the lenient parse
        "full_correct_lenient": tool_ok and _canon(call["arguments"]) == _canon(gold["arguments"]),
        "tool_correct": tool_ok,
        "arg_f1": arg_f1(call["arguments"], gold["arguments"]) if tool_ok else None,
        "schema_compliant": schema_compliant(call, tools) if tools is not None else None,
    }


def aggregate(rows: list[dict]) -> dict:
    """Mean of per-sample scores. Arg F1 only over samples with the right tool (Eq. 3)."""
    n = len(rows)
    f1s = [r["arg_f1"] for r in rows if r["arg_f1"] is not None]
    out = {"n": n}
    for k in ("json_valid", "parsed", "tool_correct", "full_correct", "full_correct_lenient"):
        out[k] = sum(r[k] for r in rows) / n if n else 0.0
    out["arg_f1"] = sum(f1s) / len(f1s) if f1s else 0.0
    sc = [r["schema_compliant"] for r in rows if r.get("schema_compliant") is not None]
    if sc:
        out["schema_compliant"] = sum(sc) / len(sc)
    return out
