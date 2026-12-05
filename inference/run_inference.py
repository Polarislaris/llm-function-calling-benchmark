"""Generate with Qwen3-1.7B (greedy, non-thinking) and save raw outputs. Used by all 4 configs.

    python inference/run_inference.py --split val --shots 0                         # A
    python inference/run_inference.py --split val --shots 3                         # B
    python inference/run_inference.py --split val --shots 0 --adapter DIR --checkpoint ep1   # C
    python inference/run_inference.py --split test --shots 3 --adapter DIR          # D

Writes outputs/runs/<run>/{config.json, prompts.jsonl, predictions.jsonl}.
Run name: {base|lora}_{split}_{k}shot[_{checkpoint}], or --run-name.
Resumable: rerun the same command and finished ids are skipped. Resuming with a different
setup (split file, demos, adapter, decoding, dtype, GPU, ...) is refused.

Final test runs of A/B/C/D must use the same GPU type, software versions, BF16 and batch size 1.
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

from fc.data import load_split  # noqa: E402
from fc.io import read_jsonl, sha256_file  # noqa: E402
from fc.paths import MODEL, RUNS_DIR, SPLIT_DIR  # noqa: E402
from fc.prompts import SYSTEM_PROMPT, build_messages, render  # noqa: E402

# The longest gold answer has 52 calls (~4,800 chars); 512 was too short.
# preprocess/token_stats.py checks every gold answer fits in MAX_NEW_TOKENS / 1.5.
MAX_NEW_TOKENS = 2048

# a run can only be resumed if these are unchanged
RESUME_KEYS = ("model", "adapter", "adapter_sha256", "split", "split_sha256", "shots", "demo_ids",
               "demos_sha256", "decoding", "max_new_tokens", "batch_size", "dtype", "device", "gpu",
               "enable_thinking", "system_prompt")


def run_name(adapter, split: str, shots: int, checkpoint: str | None = None) -> str:
    name = f"{'lora' if adapter else 'base'}_{split}_{shots}shot"
    return f"{name}_{checkpoint}" if checkpoint else name


def adapter_info(adapter: str | None) -> dict:
    """Identify the LoRA adapter: weights hash, its PEFT config, and the training run's config hash."""
    if not adapter:
        return {"adapter_sha256": None, "adapter_config": None, "train_config_sha256": None}
    d = Path(adapter)
    weights, acfg, tcfg = d / "adapter_model.safetensors", d / "adapter_config.json", d.parent / "config.json"
    if not weights.exists():
        raise SystemExit(f"no adapter_model.safetensors in {d}")
    return {
        "adapter_sha256": sha256_file(weights),
        "adapter_config": json.loads(acfg.read_text(encoding="utf-8")) if acfg.exists() else None,
        "train_config_sha256": sha256_file(tcfg) if tcfg.exists() else None,
    }


def resume_conflicts(old: dict, new: dict) -> list[str]:
    return [k for k in RESUME_KEYS if old.get(k) != new.get(k)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--shots", type=int, default=0, choices=[0, 3])
    ap.add_argument("--limit", type=int, default=None, help="first N samples only (smoke tests)")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16"])
    ap.add_argument("--adapter", default=None, help="LoRA folder, for configs C/D")
    ap.add_argument("--checkpoint", default=None, help="name suffix for the adapter, e.g. ep1")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--no-prefix-cache", action="store_true",
                    help="few-shot: turn off the demo cache (slower, same output)")
    args = ap.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.threads:
        torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.dtype == "auto":
        # GPU: BF16 (proposal). CPU: FP32, since BF16 is 2-3x slower on CPU
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
    else:
        dtype = getattr(torch, args.dtype)
    try:
        import peft
        peft_version = peft.__version__
    except ImportError:
        peft_version = None
    if args.adapter and peft_version is None:
        raise SystemExit("--adapter needs peft: pip install peft")

    run = args.run_name or run_name(args.adapter, args.split, args.shots, args.checkpoint)
    out_dir = RUNS_DIR / run
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"

    rows = load_split(args.split)
    if args.limit:
        rows = rows[: args.limit]
    demo_path = SPLIT_DIR / "fewshot_demos.jsonl"
    demos = read_jsonl(demo_path) if args.shots else None

    config = {
        "run": run, "model": MODEL, "adapter": args.adapter, "checkpoint": args.checkpoint,
        **adapter_info(args.adapter),
        "split": args.split, "split_sha256": sha256_file(SPLIT_DIR / f"{args.split}.jsonl"),
        "shots": args.shots, "demo_ids": [d["id"] for d in demos] if demos else [],
        "demos_sha256": sha256_file(demo_path) if demos else None,
        "n": len(rows), "limit": args.limit, "decoding": "greedy", "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size, "dtype": str(dtype), "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "enable_thinking": False, "system_prompt": SYSTEM_PROMPT,
        "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft_version,
        "threads": torch.get_num_threads(), "platform": platform.platform(),
    }

    done = set()
    if pred_path.exists():
        done = {json.loads(line)["id"] for line in open(pred_path, encoding="utf-8") if line.strip()}
    if done and (out_dir / "config.json").exists():
        old = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
        bad = resume_conflicts(old, config)
        if bad:
            raise SystemExit(f"[{run}] {len(done)} predictions exist with a different setup ({', '.join(bad)}). "
                             f"Delete {out_dir} or pass --run-name.")
    todo = [r for r in rows if r["id"] not in done]
    print(f"[{run}] {len(rows)} samples, {len(done)} already done, device={device}, dtype={dtype}")
    if not todo:
        print("  nothing to do")
        return

    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device).eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).eval()   # not merged: exact adapter weights

    gen_kwargs = dict(do_sample=False, temperature=None, top_p=None, top_k=None,
                      max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id)

    # record the exact prompt of every sample (proposal: record prompts)
    texts = {r["id"]: render(tok, build_messages(r, demos)) for r in rows}
    with open(out_dir / "prompts.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "prompt": texts[r["id"]]}, ensure_ascii=False) + "\n")

    # short prompts first: less padding when batch_size > 1
    todo.sort(key=lambda r: len(texts[r["id"]]))

    # Few-shot prefix cache: system prompt + 3 demos are identical for every sample,
    # so encode them once and reuse the KV cache. ~2x faster, same outputs as
    # --no-prefix-cache (checked on the v1 pilot).
    prefix_cache, prefix_len, prefix_ids = None, 0, None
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
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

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
