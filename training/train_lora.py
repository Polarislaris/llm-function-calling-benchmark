"""LoRA SFT of Qwen3-1.7B on the train split (zero-shot format, loss on the answer only).

Proposal defaults: BF16 frozen base, LoRA on q/k/v/o/gate/up/down, r=8, alpha=16,
dropout 0.05, lr 2e-4 (3% linear warmup, then linear decay), AdamW, 2 epochs,
effective batch 16, grad clip 1.0, seed 42.

    # memory / speed pilot on the longest examples (proposal: check the 24 GB budget)
    python training/train_lora.py --pilot 20
    # full run. L4 (24 GB): --micro-batch 4 --grad-ckpt ; A100: --micro-batch 16
    python training/train_lora.py --out outputs/checkpoints/lora_r8 --micro-batch 4 --grad-ckpt
    # data-scale ablation: same settings, another (nested) training set
    python training/train_lora.py --out outputs/checkpoints/lora_r8_n500 --train-file data/splits/scale/train_n500.jsonl --micro-batch 4 --grad-ckpt

Writes to --out:
  config.json        args, data hashes, versions, GPU, trainable params, skipped long examples
  train_log.jsonl    one line per optimizer step: loss, lr, grad norm, tokens, seconds
  eval_log.jsonl     one line per epoch: val loss (answer tokens, zero-shot format)
  ep1/, ep2/, ...    LoRA adapter after each epoch (adapter_model.safetensors + adapter_config.json)
  memory.json        peak memory and mean seconds per optimizer step
Stops with an error on a NaN / Inf loss.
"""
import argparse
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.data import load_split  # noqa: E402
from fc.io import read_jsonl, sha256_file  # noqa: E402
from fc.paths import CHECKPOINT_DIR, MODEL, SPLIT_DIR  # noqa: E402
from training.sft_data import (collate, encode_split, length_grouped_batches,  # noqa: E402
                               n_target_tokens)

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(CHECKPOINT_DIR / "lora_r8"))
    ap.add_argument("--train-file", default=str(SPLIT_DIR / "train.jsonl"),
                    help="training set (data-scale ablation: data/splits/scale/train_nN.jsonl)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--eff-batch", type=int, default=16, help="examples per optimizer step")
    ap.add_argument("--micro-batch", type=int, default=4, help="examples per forward pass")
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--drop-long", action="store_true", help="skip (and record) examples over --max-len")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (L4 / 24 GB)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float32"],
                    help="base model dtype; auto = bf16 on cuda, fp32 elsewhere")
    ap.add_argument("--pilot", type=int, default=0,
                    help="run N optimizer steps on the longest examples, report memory, save nothing else")
    ap.add_argument("--limit", type=int, default=None, help="first N train examples (debug only)")
    ap.add_argument("--eval-limit", type=int, default=None, help="first N val examples for val loss (debug only)")
    ap.add_argument("--log-every", type=int, default=10)
    args = ap.parse_args(argv)
    if args.eff_batch % args.micro_batch:
        ap.error("--eff-batch must be a multiple of --micro-batch")
    return args


def set_seed(seed: int):
    import torch
    random.seed(seed)
    torch.manual_seed(seed)


def schedule_steps(n_examples: int, micro: int, accum: int, epochs: int, warmup_ratio: float):
    """-> (optimizer steps per epoch, total steps, warmup steps)."""
    per_epoch = math.ceil(math.ceil(n_examples / micro) / accum)
    total = per_epoch * epochs
    return per_epoch, total, max(1, round(warmup_ratio * total))


def peak_memory_gb(device: str):
    import torch
    if device == "cuda":
        return round(torch.cuda.max_memory_allocated() / 2**30, 2)
    if device == "mps":
        return round(torch.mps.driver_allocated_memory() / 2**30, 2)   # current, not peak
    return None


def main(argv=None):
    args = parse_args(argv)
    import peft
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(args.seed)
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = args.device
    dtype = (torch.bfloat16 if device == "cuda" else torch.float32) if args.dtype == "auto" \
        else getattr(torch, args.dtype)
    accum = args.eff_batch // args.micro_batch
    out = Path(args.out) if not args.pilot else Path(args.out).with_name(Path(args.out).name + "_pilot")
    out.mkdir(parents=True, exist_ok=True)
    if not args.pilot and any(out.glob("ep*")):
        raise SystemExit(f"{out} already has checkpoints; pick a new --out")

    # ------------------------------------------------------------ data
    tok = AutoTokenizer.from_pretrained(MODEL)
    train_rows = read_jsonl(args.train_file)
    train_rows = train_rows[: args.limit] if args.limit else train_rows
    val_rows = load_split("val")[: args.eval_limit] if args.eval_limit else load_split("val")
    train, dropped = encode_split(train_rows, tok, args.max_len, args.drop_long)
    val, val_dropped = encode_split(val_rows, tok, args.max_len, args.drop_long)
    if args.pilot:
        # the longest examples first, so the first steps hit the memory peak
        train = sorted(train, key=lambda e: -len(e["input_ids"]))[: args.pilot * args.eff_batch]
    lengths = [len(e["input_ids"]) for e in train]
    per_epoch, total_steps, warmup = schedule_steps(len(train), args.micro_batch, accum,
                                                    1 if args.pilot else args.epochs, args.warmup_ratio)
    if args.pilot:
        total_steps = per_epoch = min(per_epoch, args.pilot)

    # ------------------------------------------------------------ model
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device)
    model.config.use_cache = False
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none",
        target_modules=TARGET_MODULES, task_type="CAUSAL_LM"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} dtype={dtype}  trainable {trainable:,} / {total_params:,} "
          f"({100 * trainable / total_params:.2f}%)")
    print(f"train {len(train)} examples ({len(dropped)} skipped as too long), val {len(val)}; "
          f"micro-batch {args.micro_batch} x accum {accum} = {args.eff_batch}; "
          f"{per_epoch} steps/epoch, {total_steps} total, warmup {warmup}")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    sched = get_linear_schedule_with_warmup(opt, warmup, total_steps)

    config = {
        "model": MODEL, "args": vars(args), "device": device, "dtype": str(dtype),
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "accum": accum, "steps_per_epoch": per_epoch, "total_steps": total_steps, "warmup_steps": warmup,
        "trainable_params": trainable, "total_params": total_params, "target_modules": TARGET_MODULES,
        "n_train": len(train), "n_val": len(val), "skipped_long": {"train": dropped, "val": val_dropped},
        "train_file": args.train_file, "train_sha256": sha256_file(args.train_file), "val_sha256": sha256_file(SPLIT_DIR / "val.jsonl"),
        "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
        "platform": platform.platform(), "finished": False,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    def batch_to(b):
        return {k: v.to(device) for k, v in b.items()}

    def val_loss() -> float:
        """Mean loss per answer token over val (same zero-shot format as training)."""
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for idx in length_grouped_batches([len(e["input_ids"]) for e in val], args.micro_batch, 0):
                b = [val[i] for i in idx]
                k = n_target_tokens(b)
                # num_items_in_batch=1 -> the model returns the summed token loss
                tot += model(**batch_to(collate(b, tok.pad_token_id)), num_items_in_batch=1).loss.item()
                n += k
        model.train()
        return tot / n

    # ------------------------------------------------------------ train
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    step, step_times, t_start = 0, [], time.time()
    log_f = open(out / "train_log.jsonl", "a", encoding="utf-8")
    epochs = 1 if args.pilot else args.epochs
    for epoch in range(1, epochs + 1):
        if args.pilot:
            batches = [list(range(i, min(i + args.micro_batch, len(train))))
                       for i in range(0, len(train), args.micro_batch)]
        else:
            batches = length_grouped_batches(lengths, args.micro_batch, args.seed + epoch)
        groups = [batches[i:i + accum] for i in range(0, len(batches), accum)]
        for group in groups:
            if step >= total_steps:
                break
            t0 = time.time()
            examples = [[train[i] for i in idx] for idx in group]
            n_items = sum(n_target_tokens(b) for b in examples)
            loss_val = 0.0
            for b in examples:
                # loss = summed token loss / n_items of the WHOLE optimizer step -> token-weighted mean
                loss = model(**batch_to(collate(b, tok.pad_token_id)), num_items_in_batch=n_items).loss
                loss.backward()
                loss_val += loss.item()
            if not math.isfinite(loss_val):
                raise SystemExit(f"non-finite loss {loss_val} at step {step + 1}; stopping")
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm))
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if device == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0
            step_times.append(dt)
            rec = {"epoch": epoch, "step": step, "loss": round(loss_val, 5), "lr": sched.get_last_lr()[0],
                   "grad_norm": round(grad_norm, 4), "tokens": n_items, "sec": round(dt, 2)}
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            if step % args.log_every == 0 or step == 1 or args.pilot:
                print(f"  ep {epoch} step {step}/{total_steps}  loss {loss_val:.4f}  lr {rec['lr']:.2e}  "
                      f"gnorm {grad_norm:.3f}  {dt:.1f}s/step  mem {peak_memory_gb(device)} GB", flush=True)
        if args.pilot:
            break
        vl = val_loss()
        with open(out / "eval_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"epoch": epoch, "step": step, "val_loss": round(vl, 5)}) + "\n")
        model.save_pretrained(out / f"ep{epoch}")
        print(f"== epoch {epoch}: val loss {vl:.4f}, adapter saved to {out / f'ep{epoch}'}", flush=True)
    log_f.close()

    mem = {"device": device, "gpu": config["gpu"], "peak_memory_gb": peak_memory_gb(device),
           "mean_sec_per_step": round(sum(step_times) / len(step_times), 2) if step_times else None,
           "steps": step, "micro_batch": args.micro_batch, "grad_ckpt": args.grad_ckpt,
           "longest_example_tokens": max(lengths) if lengths else None,
           "total_minutes": round((time.time() - t_start) / 60, 1)}
    (out / "memory.json").write_text(json.dumps(mem, indent=2), encoding="utf-8")
    config["finished"] = not args.pilot
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(mem, indent=2))
    if args.pilot and device == "cuda" and mem["peak_memory_gb"] > 24:
        print("WARNING: peak memory above the 24 GB budget: lower --micro-batch (keep --eff-batch) "
              "or add --grad-ckpt")


if __name__ == "__main__":
    main()
