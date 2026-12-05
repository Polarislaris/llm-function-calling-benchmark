"""Sort a wrong output into one error type (multi-call aware).

`category` = the proposal's 5 types + wrong_call_count. A miss gets the FIRST that applies:
  invalid_format      raw output is not a JSON array of 1+ calls (strict parse failed)
  wrong_call_count    number of calls differs from the gold answer
  wrong_tool          same number of calls, but the function names differ (as a multiset)
  missing_argument    after pairing calls, some gold arg is left out
  extra_argument      after pairing calls, some arg the gold doesn't have is added
  wrong_value         after pairing calls, some arg has a different value
`detail` is finer (for invalid_format it describes the content after fixing the JSON):
  content_ok          JSON broken, but the calls themselves are right
  unparseable         no call could be read at all
  missing_call / extra_call
  wrong_tool, missing_arg
  extra_arg_default   every added arg equals its schema default (and no value is wrong)
  extra_arg_other
  type_only           right value, wrong type (5.0 vs 5, "5" vs 5)
  wrong_value
Missing / extra / wrong args are collected over all paired calls (fc.metrics.align).
"""
from __future__ import annotations

import json

from .data import tool_params
from .metrics import align, same_names
from .parse import lenient_parse

TO_PROPOSAL = {
    "unparseable": "invalid_format",
    "missing_call": "wrong_call_count", "extra_call": "wrong_call_count",
    "wrong_tool": "wrong_tool",
    "missing_arg": "missing_argument",
    "extra_arg_default": "extra_argument", "extra_arg_other": "extra_argument",
    "type_only": "wrong_value", "wrong_value": "wrong_value",
}
CATEGORIES = ("invalid_format", "wrong_call_count", "wrong_tool",
              "missing_argument", "extra_argument", "wrong_value")


def loose_eq(a, b) -> bool:
    """Same value regardless of int/float/str for numbers (bools excluded); lists element-wise."""
    if a == b and type(a) is type(b):
        return True
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(loose_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return False
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


def _same(a, b) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def categorize(raw: str, sample: dict) -> tuple[str, list[str]]:
    """-> (detail, keys involved as "function.param" or function names)."""
    gold = sample["answers"]
    calls = lenient_parse(raw)
    if not calls:
        return "unparseable", []
    if len(calls) != len(gold):
        return ("missing_call" if len(calls) < len(gold) else "extra_call"), []
    if not same_names(calls, gold):
        pn = sorted(c["name"] for c in calls)
        gn = sorted(c["name"] for c in gold)
        return "wrong_tool", sorted(set(pn) ^ set(gn)) or gn

    missing, extra, diff = [], [], []
    pairs = align(calls, gold)
    paired_p, paired_g = {i for i, _ in pairs}, {j for _, j in pairs}
    for i, j in pairs:
        p, g = calls[i]["arguments"], gold[j]["arguments"]
        params = tool_params(sample["tools"], gold[j]["name"])
        name = gold[j]["name"]
        missing += [(name, k) for k in g if k not in p]
        extra += [(name, k, p[k], params.get(k)) for k in p if k not in g]
        diff += [(name, k, p[k], g[k]) for k in g if k in p and not _same(p[k], g[k])]
    # defensive: equal name multisets always pair fully, but never drop a call silently
    missing += [(gold[j]["name"], k) for j in range(len(gold)) if j not in paired_g for k in gold[j]["arguments"]]
    extra += [(calls[i]["name"], k, v, None) for i in range(len(calls)) if i not in paired_p
              for k, v in calls[i]["arguments"].items()]

    if missing:
        return "missing_arg", [f"{n}.{k}" for n, k in missing]
    if extra:
        keys = [f"{n}.{k}" for n, k, _, _ in extra]
        is_default = all(isinstance(spec, dict) and "default" in spec and loose_eq(v, spec["default"])
                         for _, _, v, spec in extra)
        return ("extra_arg_default" if is_default and not diff else "extra_arg_other"), keys
    keys = [f"{n}.{k}" for n, k, _, _ in diff]
    if diff and all(loose_eq(pv, gv) for _, _, pv, gv in diff):
        return "type_only", keys
    return "wrong_value", keys


def classify(raw: str, sample: dict, score: dict) -> tuple[str, str, list[str]]:
    """For a miss (score["full_correct"] is False) -> (category, detail, keys)."""
    if score["full_correct_lenient"]:
        detail, keys = "content_ok", []
    else:
        detail, keys = categorize(raw, sample)
    category = "invalid_format" if not score["json_valid"] else TO_PROPOSAL[detail]
    return category, detail, keys
