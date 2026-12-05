"""Turn the model's raw text into a list of function calls.

  strict   raw text must be exactly a JSON array of 1+ calls, each {"name": str, "arguments": dict}.
           Used for JSON validity and the main full-call metric.
  lenient  drops <think> tags and ```json fences, then reads every call it can find.
           Recovers slips like an extra "}" (e.g. '[{...}}, {...}]' still gives both calls).
           Used for tool acc, arg F1, call F1, call count, schema compliance and full_correct_lenient.
"""
from __future__ import annotations

import json
import re

_THINK = re.compile(r"<think>.*?</think>", re.S)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def _is_call(x) -> bool:
    return isinstance(x, dict) and isinstance(x.get("name"), str) and isinstance(x.get("arguments"), dict)


def _is_call_list(x) -> bool:
    return isinstance(x, list) and len(x) > 0 and all(_is_call(c) for c in x)


def strict_parse(raw: str) -> list[dict] | None:
    """The calls, or None if the text isn't exactly a JSON array of 1+ valid calls."""
    try:
        obj = json.loads(raw.strip())
    except json.JSONDecodeError:
        return None
    return obj if _is_call_list(obj) else None


def _first_balanced(text: str):
    # try each "[" or "{" until one starts a readable JSON
    for i, ch in enumerate(text):
        if ch in "[{":
            try:
                obj, _ = json.JSONDecoder().raw_decode(text[i:])
                return obj
            except json.JSONDecodeError:
                continue
    return None


def _scan_calls(text: str) -> list[dict]:
    """Read call objects one by one from text that may not be valid JSON as a whole.
    A readable call is skipped over as a unit, so its `arguments` dict is never read as a call."""
    calls, i, dec = [], 0, json.JSONDecoder()
    while i < len(text):
        if text[i] == "{":
            try:
                obj, end = dec.raw_decode(text, i)
            except json.JSONDecodeError:
                i += 1
                continue
            if _is_call(obj):
                calls.append(obj)
                i = end
                continue
        i += 1
    return calls


def lenient_parse(raw: str) -> list[dict]:
    """Every call found in the output, in order. Empty list if none."""
    text = _THINK.sub("", raw).strip()
    m = _FENCE.search(text)
    if m:
        text = m.group(1).strip()
    obj = _first_balanced(text)
    if _is_call_list(obj):
        return obj
    return _scan_calls(text)
