"""Prompt / target lengths in tokens -> outputs/token_stats.json, plus two length checks:

  1. every gold answer (+ <|im_end|>) fits in max_new_tokens / 1.5   (inference headroom)
  2. every train / val prompt + answer fits in the LoRA max length    (no truncation in training)

Exits with an error if a check fails.

    python preprocess/token_stats.py [--max-new-tokens 2048] [--max-len 4096]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from fc.data import BUCKETS, load_split  # noqa: E402
from fc.io import read_jsonl  # noqa: E402
from fc.paths import MODEL, OUTPUT_DIR, SPLIT_DIR  # noqa: E402
from fc.prompts import build_messages, render, target_text  # noqa: E402


def q(a):
    a = np.asarray(a)
    return {"mean": round(float(a.mean()), 1), "p50": int(np.percentile(a, 50)),
            "p95": int(np.percentile(a, 95)), "p99": int(np.percentile(a, 99)), "max": int(a.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new-tokens", type=int, default=2048, help="inference/run_inference.py default")
    ap.add_argument("--max-len", type=int, default=4096, help="training/train_lora.py default")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)
    demos = read_jsonl(SPLIT_DIR / "fewshot_demos.jsonl")
    out, problems = {}, []
    target_limit = int(args.max_new_tokens / 1.5)
    for name in ("train", "val", "test"):
        rows = load_split(name)
        zs = [len(tok(render(tok, build_messages(r)))["input_ids"]) for r in rows]
        tg = [len(tok(target_text(r))["input_ids"]) + 1 for r in rows]  # +1 for <|im_end|>
        both = list(np.add(zs, tg))
        out[name] = {"zero_shot_prompt": q(zs), "target": q(tg), "zero_shot_prompt_plus_target": q(both),
                     "target_by_call_bucket": {b: q([t for r, t in zip(rows, tg) if r["call_bucket"] == b])
                                               for b in BUCKETS}}
        if name != "train":
            fs = [len(tok(render(tok, build_messages(r, demos)))["input_ids"]) for r in rows]
            out[name]["few_shot_prompt"] = q(fs)
            out[name]["few_shot_overhead_mean"] = round(float(np.mean(np.subtract(fs, zs))), 1)

        long_target = [r["id"] for r, t in zip(rows, tg) if t > target_limit]
        if long_target:
            problems.append(f"{name}: answers longer than {target_limit} tokens: {long_target}")
        if name in ("train", "val"):
            too_long = [r["id"] for r, n in zip(rows, both) if n > args.max_len]
            if too_long:
                problems.append(f"{name}: prompt + answer longer than max_len {args.max_len}: {too_long}")

    out["checks"] = {"max_new_tokens": args.max_new_tokens, "target_limit": target_limit,
                     "max_len": args.max_len, "problems": problems}
    path = OUTPUT_DIR / "token_stats.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    if problems:
        raise SystemExit("length check failed:\n  " + "\n  ".join(problems))
    print("length checks passed")


if __name__ == "__main__":
    main()
