"""Turn the model's raw text into a function call.

  strict   raw text must be exactly [{"name": ..., "arguments": {...}}].
           Used for JSON validity and the main full-call metric.
  lenient  drops <think> tags and ```json fences, then reads the first JSON it can.
           Fixes slips like an extra "}". Used for tool acc, arg F1, schema
           compliance and the extra metric full_correct_lenient.
"""
from __future__ import annotations

import json
import re

_THINK = re.compile(r"<think>.*?</think>", re.S)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def _is_call(x) -> bool:
    return isinstance(x, dict) and isinstance(x.get("name"), str) and isinstance(x.get("arguments"), dict)


def strict_parse(raw: str):
    """Return the call, or None if the text isn't exactly one valid call."""
    try:
        obj = json.loads(raw.strip())
    except json.JSONDecodeError:
        return None
    if isinstance(obj, list) and len(obj) == 1 and _is_call(obj[0]):
        return obj[0]
    return None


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


def lenient_parse(raw: str):
    """Return (first call found or None, how many calls were found)."""
    text = _THINK.sub("", raw).strip()
    m = _FENCE.search(text)
    if m:
        text = m.group(1).strip()
    obj = _first_balanced(text)
    if _is_call(obj):
        return obj, 1
    if isinstance(obj, list):
        calls = [c for c in obj if _is_call(c)]
        return (calls[0] if calls else None), len(calls)
    return None, 0
