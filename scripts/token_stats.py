"""Prompt / target lengths in tokens -> outputs/token_stats.json.
Used for max_new_tokens and for LoRA max length / batch size.

    python scripts/token_stats.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from fc.data import SPLIT_DIR, load_split, read_jsonl  # noqa: E402
from fc.prompts import build_messages, render, target_text  # noqa: E402

MODEL = "Qwen/Qwen3-1.7B"


def q(a):
    a = np.asarray(a)
    return {"mean": round(float(a.mean()), 1), "p50": int(np.percentile(a, 50)),
            "p95": int(np.percentile(a, 95)), "p99": int(np.percentile(a, 99)), "max": int(a.max())}


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    demos = read_jsonl(SPLIT_DIR / "fewshot_demos.jsonl")
    out = {}
    for name in ("train", "val", "test"):
        rows = load_split(name)
        zs = [len(tok(render(tok, build_messages(r)))["input_ids"]) for r in rows]
        tg = [len(tok(target_text(r))["input_ids"]) + 1 for r in rows]  # +1 for <|im_end|>
        out[name] = {"zero_shot_prompt": q(zs), "target": q(tg),
                     "zero_shot_prompt_plus_target": q(np.add(zs, tg))}
        if name != "train":
            fs = [len(tok(render(tok, build_messages(r, demos)))["input_ids"]) for r in rows]
            out[name]["few_shot_prompt"] = q(fs)
            out[name]["few_shot_overhead_mean"] = round(float(np.mean(np.subtract(fs, zs))), 1)
    path = ROOT / "outputs" / "token_stats.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
