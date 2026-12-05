"""Small local baseline demo (self-test): run the base model on N samples, print every
sample's input, model output and ground truth, then the evaluation of those N samples.

Uses the same prompt, decoding, metrics and error types as the real pipeline
(fc/prompts.py, fc/metrics.py, fc/errors.py, evaluation/score.py). Results are a smoke
test only: local MPS/CPU FP32 numbers are not comparable with the final GPU BF16 runs.

    python inference/demo_baseline.py                       # 50 val samples, 0-shot
    python inference/demo_baseline.py --shots 3             # 3-shot (config B)
    python inference/demo_baseline.py --n 10 --show-prompt  # also print the full prompt
    python inference/demo_baseline.py --dry-run             # no model: echoes the ground truth

Writes outputs/runs/demo_<split>_<k>shot_n<N>/ (config, predictions, scores, summary),
overwritten on every run. The test split is refused: it stays held out until the final eval.
"""
import argparse
import json
import platform
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.score import score_run  # noqa: E402
from fc.data import load_split  # noqa: E402
from fc.errors import CATEGORIES, classify  # noqa: E402
from fc.io import read_jsonl, sha256_file  # noqa: E402
from fc.paths import MODEL, RUNS_DIR, SPLIT_DIR  # noqa: E402
from fc.prompts import SYSTEM_PROMPT, build_messages, render, target_text  # noqa: E402

LINE = "=" * 100


def pick(rows: list[dict], n: int, seed: int) -> list[dict]:
    """n random samples (fixed seed), shown in id order. Random so the demo mixes call counts."""
    rng = random.Random(seed)
    return sorted(rng.sample(rows, min(n, len(rows))), key=lambda r: r["id"])


def tool_signature(tool: dict) -> str:
    params = tool.get("parameters") or {}
    args = ", ".join(f"{k}: {v.get('type', '?')}" if isinstance(v, dict) else k for k, v in params.items())
    return f"{tool['name']}({args})"


def load_model(device_arg: str, dtype_arg: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device_arg == "auto":
        device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = device_arg
    dtype = torch.bfloat16 if (dtype_arg == "auto" and device == "cuda") else (
        torch.float32 if dtype_arg == "auto" else getattr(torch, dtype_arg))
    print(f"loading {MODEL} on {device} ({dtype}) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device).eval()

    def generate(text: str, max_new_tokens: int):
        enc = tok(text, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**enc, do_sample=False, temperature=None, top_p=None, top_k=None,
                                 max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        new = out[0, enc["input_ids"].shape[1]:]
        n_new = int((new != tok.pad_token_id).sum())
        return tok.decode(new, skip_special_tokens=True), int(enc["input_ids"].shape[1]), n_new

    info = {"device": device, "dtype": str(dtype), "torch": torch.__version__}
    return tok, generate, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--split", default="val", choices=["val", "train"],
                    help="test is held out until the final evaluation")
    ap.add_argument("--shots", type=int, default=0, choices=[0, 3])
    ap.add_argument("--seed", type=int, default=0, help="which samples to pick")
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16"])
    ap.add_argument("--show-prompt", action="store_true", help="print the full rendered prompt")
    ap.add_argument("--dry-run", action="store_true",
                    help="no model: use the ground truth as output (checks the pipeline, expect 100%%)")
    args = ap.parse_args()

    rows = pick(load_split(args.split), args.n, args.seed)
    demos = read_jsonl(SPLIT_DIR / "fewshot_demos.jsonl") if args.shots else None
    run = f"demo_{args.split}_{args.shots}shot_n{len(rows)}" + ("_dryrun" if args.dry_run else "")
    out_dir = RUNS_DIR / run
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        tok, generate, info = None, None, {"device": None, "dtype": None, "torch": None}
    else:
        tok, generate, info = load_model(args.device, args.dtype)

    config = {"run": run, "model": MODEL, "adapter": None, "split": args.split,
              "split_sha256": sha256_file(SPLIT_DIR / f"{args.split}.jsonl"), "shots": args.shots,
              "demo_ids": [d["id"] for d in demos] if demos else [], "n": len(rows), "seed": args.seed,
              "ids": [r["id"] for r in rows], "decoding": "greedy", "max_new_tokens": args.max_new_tokens,
              "enable_thinking": False, "system_prompt": SYSTEM_PROMPT, "dry_run": args.dry_run,
              **info, "platform": platform.platform(), "demo": True}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    print(LINE)
    print(f"DEMO  split={args.split}  shots={args.shots}  n={len(rows)}  "
          f"calls per answer: {dict(sorted(Counter(r['n_calls'] for r in rows).items()))}")
    print(LINE)

    preds = []
    t_all = time.time()
    for k, r in enumerate(rows, 1):
        msgs = build_messages(r, demos)
        if args.dry_run:
            text = None
            raw, n_prompt, n_new, dt = target_text(r), 0, 0, 0.0
        else:
            text = render(tok, msgs)
            t0 = time.time()
            raw, n_prompt, n_new = generate(text, args.max_new_tokens)
            dt = time.time() - t0
        preds.append({"id": r["id"], "raw": raw, "prompt_tokens": n_prompt, "new_tokens": n_new,
                      "hit_max_new_tokens": n_new >= args.max_new_tokens, "batch_seconds": round(dt, 2)})

        print(f"\n[{k}/{len(rows)}] id={r['id']}  gold calls={r['n_calls']}  candidate tools={r['n_tools']}"
              f"  |  {dt:.1f}s, prompt {n_prompt} tok, output {n_new} tok")
        print(f"INPUT  query : {r['query']}")
        print("INPUT  tools :")
        for t in r["tools"]:
            print(f"   - {tool_signature(t)}")
        if args.show_prompt and text is not None:
            print("INPUT  prompt:\n" + text)
        print(f"OUTPUT model : {raw}")
        print(f"GROUND TRUTH : {target_text(r)}")
        sys.stdout.flush()

    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    # ---------------------------------------------------------------- evaluation
    agg = score_run(out_dir)                     # same code as the real runs -> scores.jsonl, summary.json
    scores = {s["id"]: s for s in read_jsonl(out_dir / "scores.jsonl")}
    by_id = {r["id"]: r for r in rows}
    cats, details, misses = Counter(), Counter(), []
    for p in preds:
        s = scores[p["id"]]
        if not s["full_correct"]:
            c, d, keys = classify(p["raw"], by_id[p["id"]], s)
            cats[c] += 1
            details[d] += 1
            misses.append((p["id"], c, d, keys))

    print("\n" + LINE)
    print(f"EVALUATION  ({len(rows)} {args.split} samples, {args.shots}-shot, "
          f"{info['device'] or 'dry run'}, total {time.time() - t_all:.0f}s)")
    print(LINE)
    lo, hi = agg["full_correct_ci"]
    print(f"  full-call accuracy (MAIN)  {agg['full_correct']:7.1%}   95% CI [{lo:.1%}, {hi:.1%}]")
    print(f"  full-call, lenient         {agg['full_correct_lenient']:7.1%}")
    print(f"  JSON validity              {agg['json_valid']:7.1%}")
    print(f"  call count correct         {agg['count_correct']:7.1%}")
    print(f"  tool accuracy              {agg['tool_correct']:7.1%}")
    print(f"  argument F1                {agg['arg_f1']:7.3f}   (on tool-correct samples)")
    print(f"  call F1                    {agg['call_f1']:7.3f}")
    print(f"  schema compliance          {agg['schema_compliant']:7.1%}   (gold itself: {agg['gold_schema_compliant']:.1%})")
    print(f"  mean output tokens         {agg['mean_new_tokens']:7.1f}   hit max_new_tokens: {agg['hit_max_new_tokens']}")
    print(f"  mean seconds / sample      {agg['mean_sec_per_sample']:7.2f}")
    print("\n  full-call accuracy by number of gold calls:")
    for b, v in agg["by_n_calls"].items():
        print(f"    {b:>3} calls   n={v['n']:3d}   {v['full_correct']:6.1%}")
    print("\n  full-call accuracy by candidate tools:")
    for b, v in agg["by_n_tools"].items():
        print(f"    {b:>3} tools   n={v['n']:3d}   {v['full_correct']:6.1%}")
    print(f"\n  errors: {len(misses)}")
    for c in CATEGORIES:
        if cats[c]:
            print(f"    {c:20s} {cats[c]}")
    if misses:
        print("    detail:", dict(details.most_common()))
        print("    wrong ids:", ", ".join(f"{i} ({d})" for i, _, d, _ in misses))
    print(f"\n  files: {out_dir.relative_to(ROOT)}/")
    print(LINE)


if __name__ == "__main__":
    main()
