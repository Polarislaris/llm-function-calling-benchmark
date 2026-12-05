"""Training examples for LoRA SFT (zero-shot format, loss on the answer only).

The prompt is built with the SAME code as inference (fc.prompts.render, enable_thinking=False,
add_generation_prompt=True), so its tokens are exactly what the model sees at test time,
including Qwen3's empty "<think>\\n\\n</think>\\n\\n" block. The answer is tokenized on its own,
as the model generates it after the prompt, and ends with <|im_end|>, where generation stops.
"""
from __future__ import annotations

import random

from fc.prompts import build_messages, render, target_text

IGNORE = -100
END = "<|im_end|>"


def encode(sample: dict, tok, max_len: int) -> dict:
    """-> {"id", "input_ids", "labels"}; labels are IGNORE on the prompt.
    Raises ValueError if the example is longer than max_len (never truncated)."""
    prompt = render(tok, build_messages(sample))
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tok(target_text(sample) + END, add_special_tokens=False)["input_ids"]
    if p_ids != tok(prompt)["input_ids"]:
        raise AssertionError("prompt tokens differ from the inference tokenization")
    if t_ids[-1] != tok.convert_tokens_to_ids(END):
        raise AssertionError(f"{END} was not tokenized as one special token")
    ids = p_ids + t_ids
    if len(ids) > max_len:
        raise ValueError(f"id={sample['id']}: {len(ids)} tokens > max_len={max_len}")
    return {"id": sample["id"], "input_ids": ids, "labels": [IGNORE] * len(p_ids) + t_ids}


def encode_split(rows: list[dict], tok, max_len: int, drop_long: bool = False) -> tuple[list[dict], list]:
    """Encode every row. Too-long rows raise, or are skipped and returned when drop_long."""
    out, dropped = [], []
    for r in rows:
        try:
            out.append(encode(r, tok, max_len))
        except ValueError:
            if not drop_long:
                raise
            dropped.append(r["id"])
    return out, dropped


def n_target_tokens(examples: list[dict]) -> int:
    """Tokens that carry loss after the causal shift (= answer tokens incl. <|im_end|>)."""
    return sum(sum(l != IGNORE for l in e["labels"][1:]) for e in examples)


def collate(batch: list[dict], pad_id: int):
    """Right padding; padded labels are IGNORE."""
    import torch

    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), IGNORE, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for k, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[k, :L] = torch.tensor(b["input_ids"])
        lab[k, :L] = torch.tensor(b["labels"])
        att[k, :L] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


def length_grouped_batches(lengths: list[int], batch_size: int, seed: int, mega: int = 50) -> list[list[int]]:
    """Shuffle, then sort by length inside chunks of `mega` batches and cut into batches;
    finally shuffle the batch order. Less padding, still random. Every index appears once."""
    rng = random.Random(seed)
    idx = list(range(len(lengths)))
    rng.shuffle(idx)
    chunk = batch_size * mega
    batches = []
    for s in range(0, len(idx), chunk):
        part = sorted(idx[s:s + chunk], key=lambda i: -lengths[i])
        batches += [part[i:i + batch_size] for i in range(0, len(part), batch_size)]
    rng.shuffle(batches)
    return batches
