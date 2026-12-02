"""The one prompt format, shared by all 4 configs (A/B/C/D) and by LoRA training.

LoRA training (zero-shot format, per the proposal):
  input  = render(tok, build_messages(sample))
  target = target_text(sample) + "<|im_end|>"      loss on target tokens only
"""
from __future__ import annotations

import json

SYSTEM_PROMPT = (
    "You are a function-calling assistant. You are given a list of available tools "
    "(JSON) and a user query. Respond with a JSON array containing exactly one "
    "function call, in the form "
    '[{"name": "<tool name>", "arguments": {"<parameter>": <value>}}]. '
    "Use only a tool from the list and only parameters defined for that tool. "
    "Give argument values with the type the schema expects. Include optional "
    "parameters only when the query specifies them. Output only the JSON array, "
    "with no explanation."
)


def format_tools(tools: list[dict]) -> str:
    # one tool per line, compact JSON, full schema incl. descriptions
    return "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)


def user_turn(sample: dict) -> str:
    return f"Available tools:\n{format_tools(sample['tools'])}\n\nQuery: {sample['query']}"


def target_text(sample: dict) -> str:
    """Expected output: the gold call as a 1-item JSON array (same shape as xLAM answers)."""
    return json.dumps([sample["answer"]], ensure_ascii=False)


def build_messages(sample: dict, demos: list[dict] | None = None) -> list[dict]:
    """No demos = zero-shot. Each demo becomes an earlier user/assistant turn
    with its own tool list."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for d in demos or []:
        msgs.append({"role": "user", "content": user_turn(d)})
        msgs.append({"role": "assistant", "content": target_text(d)})
    msgs.append({"role": "user", "content": user_turn(sample)})
    return msgs


def render(tok, messages: list[dict]) -> str:
    """Qwen3 chat template, non-thinking mode."""
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
