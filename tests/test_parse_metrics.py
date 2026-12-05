"""Parsing and metrics, single- and multi-call.

    python tests/test_parse_metrics.py      (or: python -m pytest tests -q)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.metrics import (aggregate, align, arg_f1, call_f1, same_calls,  # noqa: E402
                        schema_compliant, score_one)
from fc.parse import lenient_parse, strict_parse  # noqa: E402

GOLD = [{"name": "f", "arguments": {"a": 5, "b": "x"}}]


def c(name, **args):
    return {"name": name, "arguments": args}


# ---------------------------------------------------------------- parse
def test_strict_parse():
    assert strict_parse('[{"name": "f", "arguments": {"a": 5}}]') == [c("f", a=5)]
    assert strict_parse('[{"name": "f", "arguments": {}}, {"name": "g", "arguments": {}}]') == [c("f"), c("g")]
    assert strict_parse("[]") is None                                          # no call
    assert strict_parse('{"name": "f", "arguments": {}}') is None             # not an array
    assert strict_parse('[{"name": "f", "arguments": {"a": 5}}}]') is None    # extra "}", a real model output
    assert strict_parse('[{"name": "f", "arguments": {}}, 3]') is None        # non-call element
    assert strict_parse('```json\n[{"name": "f", "arguments": {}}]\n```') is None


def test_lenient_parse():
    assert lenient_parse('[{"name": "f", "arguments": {"a": 5}}}]') == [c("f", a=5)]
    # extra "}" after the first of two calls: both calls still recovered
    assert lenient_parse('[{"name": "f", "arguments": {"a": 1}}}, {"name": "g", "arguments": {}}]') \
        == [c("f", a=1), c("g")]
    assert lenient_parse('<think>\n\n</think>\n```json\n[{"name": "f", "arguments": {}}]\n```') == [c("f")]
    assert lenient_parse("I cannot help") == []
    # a call-shaped dict inside arguments is not read as a second call
    nested = '[{"name": "f", "arguments": {"x": {"name": "inner", "arguments": {}}}}'   # missing "]"
    assert lenient_parse(nested) == [c("f", x={"name": "inner", "arguments": {}})]


# ---------------------------------------------------------------- matching
def test_same_calls_order_free_repeat_sensitive_types_kept():
    assert same_calls([c("f", a=1), c("g", s="x")], [c("g", s="x"), c("f", a=1)])
    assert not same_calls([c("f", a=1)], [c("f", a=1), c("f", a=1)])
    assert not same_calls([c("f", a=5.0)], [c("f", a=5)])
    assert not same_calls([c("f", a="5")], [c("f", a=5)])


def test_align_picks_best_pairing():
    gold = [c("f", a=1, b=2), c("f", a=3, b=4)]
    pred = [c("f", a=3, b=4), c("f", a=1, b=9)]
    assert sorted(align(pred, gold)) == [(0, 1), (1, 0)]
    assert arg_f1(pred, gold) == 2 * 3 / (2 * 3 + 1 + 1)        # TP 3, FP 1, FN 1
    assert align([c("g", s="x")], [c("f", a=1)]) == []          # different names never pair


def test_arg_f1_and_call_f1():
    assert arg_f1([], []) == 1.0
    assert arg_f1([c("f")], [c("f")]) == 1.0
    assert arg_f1([c("f", a=1, c=2)], [c("f", a=1)]) == 2 / 3   # same as the old single-call test
    assert arg_f1([c("f", a=1), c("g", s="x")], [c("f", a=1)]) == 2 / 3   # unpaired call's arg = FP
    assert call_f1([c("f", a=1), c("f", a=2)], [c("f", a=1), c("f", a=3)]) == 0.5
    assert call_f1([], [c("f", a=1)]) == 0.0
    assert call_f1([c("f", a=1)], [c("f", a=1)]) == 1.0


# ---------------------------------------------------------------- score_one
def test_single_call_same_as_old_metrics():
    assert score_one('[{"arguments": {"b": "x", "a": 5}, "name": "f"}]', GOLD)["full_correct"]
    s = score_one('[{"name": "f", "arguments": {"a": "5", "b": "x"}}]', GOLD)
    assert s["tool_correct"] and not s["full_correct"] and s["arg_f1"] == 0.5
    assert not score_one('[{"name": "f", "arguments": {"a": 5.0, "b": "x"}}]', GOLD)["full_correct"]
    s = score_one('[{"name": "f", "arguments": {"a": 5, "b": "x"}}}]', GOLD)
    assert not s["json_valid"] and not s["full_correct"] and s["full_correct_lenient"]  # Eq. 2: malformed = wrong


def test_multi_call_scores():
    gold = [c("f", a=1), c("g", s="x")]
    s = score_one('[{"name": "g", "arguments": {"s": "x"}}, {"name": "f", "arguments": {"a": 1}}]', gold)
    assert s["json_valid"] and s["full_correct"] and s["count_correct"] and s["call_f1"] == 1.0
    s = score_one('[{"name": "f", "arguments": {"a": 1}}]', gold)                 # missed a call
    assert s["json_valid"] and not s["full_correct"] and not s["count_correct"]
    assert not s["tool_correct"] and s["arg_f1"] is None and s["call_f1"] == 2 / 3
    s = score_one('[{"name": "f", "arguments": {"a": 2}}, {"name": "g", "arguments": {"s": "x"}}]', gold)
    assert s["tool_correct"] and not s["full_correct"] and s["arg_f1"] == 0.5 and s["call_f1"] == 0.5
    s = score_one("sorry", gold)
    assert not s["parsed"] and s["n_pred_calls"] == 0 and not s["tool_correct"] and s["call_f1"] == 0.0


def test_schema_compliant():
    tools = [{"name": "f", "parameters": {
        "a": {"type": "int"}, "x": {"type": "float"}, "s": {"type": "str, optional"},
        "l": {"type": "List[int]", "default": []}}},
        {"name": "g", "parameters": {"t": {"type": "str"}}}]
    ok = lambda *calls: schema_compliant(list(calls), tools)  # noqa: E731
    assert ok(c("f", a=1, x=2))                       # int is fine for a float
    assert ok(c("f", a=1, x=2.5, s="hi", l=[1]))
    assert not ok(c("f", x=2.5))                      # required "a" missing
    assert not ok(c("f", a="1", x=2.5))               # wrong type
    assert not ok(c("f", a=True, x=2.5))              # bool is not an int
    assert not ok(c("f", a=1, x=2.5, zz=0))           # made-up param
    assert not ok(c("h"))                             # tool not in list
    assert ok(c("f", a=1, x=2), c("g", t="y"))
    assert not ok(c("f", a=1, x=2), c("g", t=3))      # one bad call is enough
    assert not schema_compliant([], tools) and not schema_compliant(None, tools)


def test_aggregate():
    rows = [score_one('[{"name": "f", "arguments": {"a": 5, "b": "x"}}]', GOLD),
            score_one('[{"name": "g", "arguments": {}}]', GOLD)]
    out = aggregate(rows)
    assert out["n"] == 2 and out["full_correct"] == 0.5 and out["tool_correct"] == 0.5
    assert out["arg_f1"] == 1.0                       # only over the tool-correct sample
    assert out["call_f1"] == 0.5 and out["mean_pred_calls"] == 1.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
