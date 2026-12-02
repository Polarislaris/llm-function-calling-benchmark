"""Generate with Qwen3-1.7B (greedy, non-thinking) and save raw outputs.

    python scripts/run_baseline.py --split val --shots 0                  # A
    python scripts/run_baseline.py --split val --shots 3                  # B
    python scripts/run_baseline.py --split val --shots 0 --adapter DIR    # C (--shots 3: D)

Writes outputs/<run>/{config.json, prompts.jsonl, predictions.jsonl}.
Resumable: rerun the same command and finished ids are skipped.
"""
import argparse
import copy
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from fc.data import SPLIT_DIR, load_split, read_jsonl  # noqa: E402
from fc.prompts import SYSTEM_PROMPT, build_messages, render  # noqa: E402

MODEL = "Qwen/Qwen3-1.7B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--shots", type=int, default=0, choices=[0, 3])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16"])
    ap.add_argument("--adapter", default=None, help="LoRA folder, for configs C/D")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--no-prefix-cache", action="store_true",
                    help="few-shot: turn off the demo cache (slower, same output)")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.dtype == "auto":
        # GPU: BF16 (proposal). CPU: FP32, since BF16 is 2-3x slower on CPU
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
    else:
        dtype = getattr(torch, args.dtype)

    model_tag = "lora" if args.adapter else "base"
    run = args.run_name or f"{model_tag}_{args.split}_{args.shots}shot"
    out_dir = ROOT / "outputs" / run
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"

    rows = load_split(args.split)
    if args.limit:
        rows = rows[: args.limit]
    demos = read_jsonl(SPLIT_DIR / "fewshot_demos.jsonl") if args.shots else None

    done = set()
    if pred_path.exists():
        done = {json.loads(line)["id"] for line in open(pred_path, encoding="utf-8")}
    todo = [r for r in rows if r["id"] not in done]
    print(f"[{run}] {len(rows)} samples, {len(done)} already done, device={device}, dtype={dtype}")

    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device).eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).eval()

    gen_kwargs = dict(do_sample=False, temperature=None, top_p=None, top_k=None,
                      max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id)
    config = {
        "run": run, "model": MODEL, "adapter": args.adapter, "split": args.split,
        "shots": args.shots, "demo_ids": [d["id"] for d in demos] if demos else [],
        "n": len(rows), "decoding": "greedy", "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size, "dtype": str(dtype), "device": device,
        "enable_thinking": False, "system_prompt": SYSTEM_PROMPT,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "threads": torch.get_num_threads(), "platform": platform.platform(),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))

    # record the exact prompt of every sample (proposal: record prompts)
    texts = {r["id"]: render(tok, build_messages(r, demos)) for r in rows}
    with open(out_dir / "prompts.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "prompt": texts[r["id"]]}, ensure_ascii=False) + "\n")

    # short prompts first: less padding when batch_size > 1
    todo.sort(key=lambda r: len(texts[r["id"]]))

    # Few-shot prefix cache: system prompt + 3 demos are identical for every sample,
    # so encode them once and reuse the KV cache. ~2x faster, same outputs as
    # --no-prefix-cache (checked).
    prefix_cache, prefix_len = None, 0
    if demos and not args.no_prefix_cache:
        assert args.batch_size == 1, "demo cache only works with batch_size=1"
        # shared prefix = everything before the last user turn
        t0_text = texts[todo[0]["id"]]
        prefix_text = t0_text[: t0_text.rfind("<|im_start|>user")]
        prefix_ids = tok(prefix_text, return_tensors="pt")["input_ids"].to(device)
        prefix_len = prefix_ids.shape[1]
        for r in todo:  # every prompt must start with it
            assert texts[r["id"]].startswith(prefix_text)
        with torch.no_grad():
            prefix_cache = model(prefix_ids, use_cache=True).past_key_values
        print(f"  prefix cache: {prefix_len} tokens shared by all prompts")
    config["prefix_cache_tokens"] = prefix_len
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
    t_all = time.time()
    with open(pred_path, "a", encoding="utf-8", newline="\n") as f:
        for i in range(0, len(todo), args.batch_size):
            batch = todo[i: i + args.batch_size]
            enc = tok([texts[r["id"]] for r in batch], return_tensors="pt", padding=True).to(device)
            t0 = time.time()
            kw = dict(gen_kwargs)
            if prefix_cache is not None:
                assert torch.equal(enc["input_ids"][0, :prefix_len], prefix_ids[0])
                kw["past_key_values"] = copy.deepcopy(prefix_cache)  # copy: generate() mutates the cache
            with torch.no_grad():
                out = model.generate(**enc, **kw)
            dt = time.time() - t0
            new = out[:, enc["input_ids"].shape[1]:]
            for r, ids, mask in zip(batch, new, enc["attention_mask"]):
                n_new = int((ids != tok.pad_token_id).sum())
                f.write(json.dumps({
                    "id": r["id"],
                    "raw": tok.decode(ids, skip_special_tokens=True),
                    "prompt_tokens": int(mask.sum()),
                    "new_tokens": n_new,
                    "hit_max_new_tokens": n_new >= args.max_new_tokens,
                    "batch_seconds": round(dt, 2),
                }, ensure_ascii=False) + "\n")
            f.flush()
            k = i + len(batch)
            el = time.time() - t_all
            print(f"  {k}/{len(todo)}  {dt:.1f}s/batch  eta {el / k * (len(todo) - k) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
