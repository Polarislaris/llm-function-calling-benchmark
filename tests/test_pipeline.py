"""Unit tests for cleaning, parsing, prompts and metrics.

    python tests/test_pipeline.py      (or: python -m pytest tests -q)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.data import clean, norm_query  # noqa: E402
from fc.metrics import arg_f1, schema_compliant, score_one  # noqa: E402
from fc.parse import lenient_parse, strict_parse  # noqa: E402
from fc.prompts import build_messages, target_text  # noqa: E402

GOLD = {"name": "f", "arguments": {"a": 5, "b": "x"}}


def test_strict_parse():
    assert strict_parse('[{"name": "f", "arguments": {"a": 5}}]') == {"name": "f", "arguments": {"a": 5}}
    assert strict_parse('{"name": "f", "arguments": {}}') is None          # not an array
    assert strict_parse('[{"name": "f", "arguments": {}}, {"name": "g", "arguments": {}}]') is None
    assert strict_parse('[{"name": "f", "arguments": {"a": 5}}}]') is None  # extra "}", a real model output


def test_lenient_parse_recovers_extra_brace_and_fence():
    call, n = lenient_parse('[{"name": "f", "arguments": {"a": 5}}}]')
    assert call == {"name": "f", "arguments": {"a": 5}} and n == 1
    call, _ = lenient_parse('<think>\n\n</think>\n```json\n[{"name": "f", "arguments": {}}]\n```')
    assert call["name"] == "f"
    assert lenient_parse("I cannot help")[0] is None


def test_match_keeps_types_ignores_key_order():
    assert score_one('[{"arguments": {"b": "x", "a": 5}, "name": "f"}]', GOLD)["full_correct"]
    s = score_one('[{"name": "f", "arguments": {"a": "5", "b": "x"}}]', GOLD)
    assert s["tool_correct"] and not s["full_correct"] and s["arg_f1"] == 0.5
    assert not score_one('[{"name": "f", "arguments": {"a": 5.0, "b": "x"}}]', GOLD)["full_correct"]


def test_strict_vs_lenient_full_call():
    s = score_one('[{"name": "f", "arguments": {"a": 5, "b": "x"}}}]', GOLD)
    assert not s["json_valid"] and not s["full_correct"] and s["full_correct_lenient"]  # Eq. 2: malformed = wrong


def test_arg_f1_edge_cases():
    assert arg_f1({}, {}) == 1.0
    assert arg_f1({"a": 1, "c": 2}, {"a": 1}) == 2 / 3


def test_schema_compliant():
    tools = [{"name": "f", "parameters": {
        "a": {"type": "int"}, "x": {"type": "float"}, "s": {"type": "str, optional"},
        "l": {"type": "List[int]", "default": []}}}]
    ok = lambda args: schema_compliant({"name": "f", "arguments": args}, tools)
    assert ok({"a": 1, "x": 2})                 # int is fine for a float
    assert ok({"a": 1, "x": 2.5, "s": "hi", "l": [1]})
    assert not ok({"x": 2.5})                   # required "a" missing
    assert not ok({"a": "1", "x": 2.5})         # wrong type
    assert not ok({"a": True, "x": 2.5})        # bool is not an int
    assert not ok({"a": 1, "x": 2.5, "zz": 0})  # made-up param
    assert not schema_compliant({"name": "g", "arguments": {}}, tools)  # tool not in list
    assert not schema_compliant(None, tools)


def _raw(i, q, answers, tools):
    return {"id": i, "query": q, "answers": json.dumps(answers), "tools": json.dumps(tools)}


def test_clean_filters_and_dedup():
    t = [{"name": "f", "description": "", "parameters": {"a": {"type": "int", "description": ""}}}]
    raw = [
        _raw(0, "Q one", [{"name": "f", "arguments": {"a": 1}}], t),
        _raw(1, "q  ONE ", [{"name": "f", "arguments": {"a": 1}}], t),            # same query as 0
        _raw(2, "two", [{"name": "f", "arguments": {"a": 1}}] * 2, t),             # multi-call
        _raw(3, "three", [{"name": "f", "arguments": {"a": 1}}], t + t),           # dup tool names
        _raw(4, "four", [{"name": "f", "arguments": {"zz": 1}}], t),               # arg not in schema
        _raw(5, "five", [{"name": "f", "arguments": {"a": 1}}], t),
        _raw(6, "Five", [{"name": "f", "arguments": {"a": 2}}], t),                # same query as 5, different answer
    ]
    pool, st = clean(raw)
    assert [s["id"] for s in pool] == [0]
    assert st["drop_duplicate_query"] == 1 and st["drop_conflicting_duplicate_query"] == 2
    assert st["drop_not_single_call"] == 1 and st["drop_duplicate_tool_name"] == 1
    assert st["drop_arg_not_in_schema"] == 1
    assert norm_query("  A\tb ") == "a b"


def test_prompt_shapes():
    s = {"query": "hi", "tools": [{"name": "f"}], "answer": {"name": "f", "arguments": {}}}
    assert [m["role"] for m in build_messages(s)] == ["system", "user"]
    assert [m["role"] for m in build_messages(s, [s, s, s])] == ["system"] + ["user", "assistant"] * 3 + ["user"]
    assert json.loads(target_text(s)) == [s["answer"]]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
