"""Metrics for single-turn function calling with one or more calls per answer.

Calls are compared as multisets: order ignored, repeats counted. Inside a call, key
order is ignored and types are kept (5, "5" and 5.0 all differ).

  full_correct          MAIN (Eq. 2). Strict parse of the raw text; the predicted call
                        multiset equals the gold one. Malformed output = wrong.
  full_correct_lenient  extra. Same match after fixing small JSON slips.
  json_valid            raw text is a JSON array of 1+ calls.
  count_correct         number of predicted calls = number of gold calls.
  tool_correct  (Eq. 1) multiset of predicted function names = gold (incl. how often each is called).
  arg_f1        (Eq. 3) F1 over (param, value) pairs after pairing predicted and gold calls;
                        only on tool-correct samples.
  call_f1               F1 over whole calls (a call counts only if it is exactly right).
  schema_compliant      every predicted call fits its tool's schema.
All but json_valid / full_correct use the lenient parse, so format errors and content
errors can be told apart (the proposal's "documented normalization").
With one gold call and one predicted call, every metric equals the old single-call one.
"""
from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from .data import canon_call, is_optional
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


# ---------------------------------------------------------------- schema
def call_compliant(call: dict | None, tools: list[dict]) -> bool:
    """One call: function is in the tool list, every arg is in its schema with the right
    type, and no required arg is missing."""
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


def schema_compliant(calls: list[dict] | None, tools: list[dict]) -> bool:
    """Every call compliant; an empty / missing prediction is not."""
    return bool(calls) and all(call_compliant(c, tools) for c in calls)


# ---------------------------------------------------------------- matching
def _canon(v) -> str:
    # same value -> same string, key order ignored
    return json.dumps(v, sort_keys=True, ensure_ascii=False)


def _pairs(args: dict) -> set:
    return {(k, _canon(v)) for k, v in args.items()}


def same_calls(pred: list[dict], gold: list[dict]) -> bool:
    """Equal as multisets of calls: order ignored, repeats counted."""
    return Counter(map(canon_call, pred)) == Counter(map(canon_call, gold))


def same_names(pred: list[dict], gold: list[dict]) -> bool:
    """Equal as multisets of function names."""
    return Counter(c["name"] for c in pred) == Counter(c["name"] for c in gold)


def align(pred: list[dict], gold: list[dict]) -> list[tuple[int, int]]:
    """One-to-one pairing of predicted and gold calls. Only calls with the same name can
    pair; among all pairings, take the one with the most shared (param, value) pairs."""
    if not pred or not gold:
        return []
    score = np.zeros((len(pred), len(gold)))
    for i, p in enumerate(pred):
        for j, g in enumerate(gold):
            if p["name"] == g["name"]:
                score[i, j] = 1 + len(_pairs(p["arguments"]) & _pairs(g["arguments"]))
    rows, cols = linear_sum_assignment(score, maximize=True)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if score[i, j] > 0]


def arg_counts(pred: list[dict], gold: list[dict]) -> tuple[int, int, int]:
    """(TP, FP, FN) of (param, value) pairs, summed over paired calls. Args of an
    unpaired predicted call are all FP; args of an unpaired gold call are all FN."""
    pairs = align(pred, gold)
    tp = fp = fn = 0
    for i, j in pairs:
        p, g = _pairs(pred[i]["arguments"]), _pairs(gold[j]["arguments"])
        tp += len(p & g)
        fp += len(p - g)
        fn += len(g - p)
    paired_p, paired_g = {i for i, _ in pairs}, {j for _, j in pairs}
    fp += sum(len(c["arguments"]) for i, c in enumerate(pred) if i not in paired_p)
    fn += sum(len(c["arguments"]) for j, c in enumerate(gold) if j not in paired_g)
    return tp, fp, fn


def arg_f1(pred: list[dict], gold: list[dict]) -> float:
    """F1 over (param, value) pairs (Eq. 3). Nothing to compare on either side counts as 1."""
    tp, fp, fn = arg_counts(pred, gold)
    return 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def call_f1(pred: list[dict], gold: list[dict]) -> float:
    """F1 over whole calls: a predicted call counts only if it exactly matches a gold call."""
    if not pred:
        return 0.0
    hit = sum((Counter(map(canon_call, pred)) & Counter(map(canon_call, gold))).values())
    return 2 * hit / (len(pred) + len(gold))


# ---------------------------------------------------------------- per sample / aggregate
def score_one(raw: str, gold: list[dict], tools: list[dict] | None = None) -> dict:
    """Score one raw output against the gold calls. Pass tools to get schema compliance."""
    strict = strict_parse(raw)
    calls = lenient_parse(raw)
    names_ok = bool(calls) and same_names(calls, gold)
    return {
        "json_valid": strict is not None,
        "parsed": bool(calls),
        "n_pred_calls": len(calls),
        "count_correct": len(calls) == len(gold),
        "tool_correct": names_ok,
        # MAIN (Eq. 2): malformed output counts as wrong
        "full_correct": strict is not None and same_calls(strict, gold),
        # extra: same match on the lenient parse
        "full_correct_lenient": bool(calls) and same_calls(calls, gold),
        "arg_f1": arg_f1(calls, gold) if names_ok else None,
        "call_f1": call_f1(calls, gold),
        "schema_compliant": schema_compliant(calls, tools) if tools is not None else None,
    }


RATE_KEYS = ("json_valid", "parsed", "count_correct", "tool_correct",
             "full_correct", "full_correct_lenient")

# Breakdown buckets (summary.json, errors_summary.json, figures). 3+ calls are merged so
# every group has enough samples.
GROUP_ORDER = {
    "by_n_calls": ("1", "2", "3+"),
    "by_n_tools": ("1", "2-3", "4+"),
    "by_n_args": ("0-1", "2-3", "4+"),
    "by_multi_call_kind": ("same_fn", "different_fns", "mixed"),   # multi-call samples only
}


def groups_of(sample: dict) -> dict[str, str | None]:
    """The bucket of an annotated split sample in each breakdown (None = not in that breakdown)."""
    n, t, a, d = sample["n_calls"], sample["n_tools"], sample["n_args"], sample["n_distinct_fns"]
    return {
        "by_n_calls": "1" if n == 1 else ("2" if n == 2 else "3+"),
        "by_n_tools": "1" if t == 1 else ("2-3" if t <= 3 else "4+"),
        "by_n_args": "0-1" if a <= 1 else ("2-3" if a <= 3 else "4+"),
        "by_multi_call_kind": None if n == 1 else ("same_fn" if d == 1 else ("different_fns" if d == n else "mixed")),
    }


def aggregate(rows: list[dict]) -> dict:
    """Means of per-sample scores. Arg F1 only over samples with the right tools (Eq. 3)."""
    n = len(rows)
    out = {"n": n}
    for k in RATE_KEYS:
        out[k] = sum(r[k] for r in rows) / n if n else 0.0
    out["call_f1"] = sum(r["call_f1"] for r in rows) / n if n else 0.0
    f1s = [r["arg_f1"] for r in rows if r["arg_f1"] is not None]
    out["arg_f1"] = sum(f1s) / len(f1s) if f1s else 0.0
    sc = [r["schema_compliant"] for r in rows if r.get("schema_compliant") is not None]
    if sc:
        out["schema_compliant"] = sum(sc) / len(sc)
    out["mean_pred_calls"] = sum(r["n_pred_calls"] for r in rows) / n if n else 0.0
    return out
