"""Prompt shapes.

    python tests/test_prompts.py      (or: python -m pytest tests -q)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.prompts import SYSTEM_PROMPT, build_messages, target_text, user_turn  # noqa: E402


def test_prompt_shapes():
    s = {"query": "hi", "tools": [{"name": "f"}], "answers": [{"name": "f", "arguments": {}}]}
    assert [m["role"] for m in build_messages(s)] == ["system", "user"]
    assert [m["role"] for m in build_messages(s, [s, s, s])] == ["system"] + ["user", "assistant"] * 3 + ["user"]
    assert build_messages(s)[1]["content"] == user_turn(s)


def test_target_text_is_the_answers_list():
    s = {"answers": [{"name": "f", "arguments": {"a": 1}}, {"name": "g", "arguments": {}}]}
    assert json.loads(target_text(s)) == s["answers"]           # order kept
    assert json.loads(target_text({"answers": s["answers"][:1]})) == s["answers"][:1]


def test_system_prompt_allows_several_calls():
    assert "one call for each" in SYSTEM_PROMPT and "exactly one" not in SYSTEM_PROMPT


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
