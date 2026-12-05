"""Error categories (fc/errors.py).

    python tests/test_errors.py      (or: python -m pytest tests -q)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.errors import TO_PROPOSAL, categorize, classify, loose_eq  # noqa: E402
from fc.metrics import score_one  # noqa: E402

TOOLS = [{"name": "f", "parameters": {"a": {"type": "int"}, "u": {"type": "str, optional", "default": "m"}}},
         {"name": "g", "parameters": {"s": {"type": "str"}}}]
SAMPLE = {"tools": TOOLS, "answers": [{"name": "f", "arguments": {"a": 5}},
                                      {"name": "g", "arguments": {"s": "x"}}]}


def out(*calls):
    return json.dumps([{"name": n, "arguments": a} for n, a in calls])


def cat(raw, sample=SAMPLE):
    s = score_one(raw, sample["answers"], sample["tools"])
    assert not s["full_correct"]
    return classify(raw, sample, s)


def test_loose_eq():
    assert loose_eq(5, 5.0) and loose_eq("5", 5) and loose_eq([1, 2], [1.0, "2"])
    assert not loose_eq(True, 1) and not loose_eq("a", "b") and not loose_eq([1], [1, 2])


def test_categories_in_order():
    assert cat("I can't do that") == ("invalid_format", "unparseable", [])
    assert cat(out(("f", {"a": 5}))) == ("wrong_call_count", "missing_call", [])
    assert cat(out(("f", {"a": 5}), ("g", {"s": "x"}), ("g", {"s": "y"}))) == \
        ("wrong_call_count", "extra_call", [])
    assert cat(out(("f", {"a": 5}), ("f", {"a": 6})))[:2] == ("wrong_tool", "wrong_tool")
    assert cat(out(("f", {}), ("g", {"s": "x"}))) == ("missing_argument", "missing_arg", ["f.a"])
    assert cat(out(("f", {"a": 5, "u": "m"}), ("g", {"s": "x"}))) == \
        ("extra_argument", "extra_arg_default", ["f.u"])
    assert cat(out(("f", {"a": 5, "u": "z"}), ("g", {"s": "x"}))) == \
        ("extra_argument", "extra_arg_other", ["f.u"])
    assert cat(out(("f", {"a": 5.0}), ("g", {"s": "x"}))) == ("wrong_value", "type_only", ["f.a"])
    assert cat(out(("g", {"s": "y"}), ("f", {"a": 5}))) == ("wrong_value", "wrong_value", ["g.s"])


def test_missing_beats_extra_and_wrong_value():
    # one call misses an arg, the other has a wrong value -> missing_argument (first rule that applies)
    assert cat(out(("f", {}), ("g", {"s": "y"})))[0] == "missing_argument"


def test_invalid_format_details():
    broken_ok = '[{"name": "f", "arguments": {"a": 5}}}, {"name": "g", "arguments": {"s": "x"}}]'
    assert cat(broken_ok) == ("invalid_format", "content_ok", [])
    broken_bad = '[{"name": "f", "arguments": {"a": 6}}}, {"name": "g", "arguments": {"s": "x"}}]'
    assert cat(broken_bad) == ("invalid_format", "wrong_value", ["f.a"])


def test_categorize_parallel_same_function():
    sample = {"tools": TOOLS, "answers": [{"name": "f", "arguments": {"a": 1}},
                                          {"name": "f", "arguments": {"a": 2}}]}
    # right calls in the other order: correct, not an error
    assert score_one(out(("f", {"a": 2}), ("f", {"a": 1})), sample["answers"])["full_correct"]
    # one value wrong: pairing keeps the right call matched, the other is wrong_value
    assert categorize(out(("f", {"a": 2}), ("f", {"a": 3})), sample) == ("wrong_value", ["f.a"])


def test_every_detail_maps_to_a_category():
    assert set(TO_PROPOSAL.values()) <= {"invalid_format", "wrong_call_count", "wrong_tool",
                                         "missing_argument", "extra_argument", "wrong_value"}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
