"""Print a compact summary of every scored run and every LoRA training run, to copy and paste.

    python evaluation/show_results.py                 # all runs + all training runs
    python evaluation/show_results.py base_val lora   # only runs whose name contains one of these

Run evaluation/score.py (and error_breakdown.py) first; unscored runs are listed as such.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.paths import CHECKPOINT_DIR, RUNS_DIR  # noqa: E402


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _jsonl(p: Path) -> list:
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()] if p.exists() else []


def show_runs(runs_dir: Path, filters: list[str]):
    print("== RUNS")
    dirs = sorted(d for d in runs_dir.glob("*") if d.is_dir())
    dirs = [d for d in dirs if not filters or any(f in d.name for f in filters)]
    if not dirs:
        print("  (none)")
    for d in dirs:
        cfg, s, e = _load(d / "config.json") or {}, _load(d / "summary.json"), _load(d / "errors_summary.json")
        n_pred = len(_jsonl(d / "predictions.jsonl"))
        if s is None:
            print(f"  {d.name}: {n_pred} predictions, NOT SCORED (run evaluation/score.py)")
            continue
        lo, hi = s["full_correct_ci"]
        print(f"  {d.name}  [{cfg.get('gpu') or cfg.get('device')}, {cfg.get('dtype')}]"
              f"  n={s['n']}{'' if s.get('complete') else ' (INCOMPLETE)'}")
        print(f"    full {s['full_correct']:.4f} [{lo:.3f}, {hi:.3f}] | lenient {s['full_correct_lenient']:.4f}"
              f" | json {s['json_valid']:.4f} | count {s['count_correct']:.4f} | tool {s['tool_correct']:.4f}"
              f" | argF1 {s['arg_f1']:.4f} | callF1 {s['call_f1']:.4f} | schema {s['schema_compliant']:.4f}"
              f" (gold {s['gold_schema_compliant']:.4f})")
        print("    by calls: " + "  ".join(f"{k}: {v['full_correct']:.3f} (n={v['n']})"
                                         for k, v in s["by_n_calls"].items()))
        print("    by tools: " + "  ".join(f"{k}: {v['full_correct']:.3f} (n={v['n']})"
                                         for k, v in s["by_n_tools"].items()))
        print(f"    tokens: prompt {s['mean_prompt_tokens']}, output {s['mean_new_tokens']}, "
              f"hit max {s['hit_max_new_tokens']} | {s['mean_sec_per_sample']} s/sample")
        if e:
            cats = "  ".join(f"{k} {v}" for k, v in e["category"].items() if v)
            print(f"    errors {e['n_errors']}: {cats or '-'}")
            print(f"    detail: {e['detail']}")


def show_training(ckpt_dir: Path):
    print("== TRAINING")
    dirs = sorted(d for d in ckpt_dir.glob("*") if d.is_dir() and (d / "config.json").exists())
    if not dirs:
        print("  (none)")
    for d in dirs:
        cfg = _load(d / "config.json")
        a = cfg["args"]
        print(f"  {d.name}  [{cfg.get('gpu') or cfg['device']}, {cfg['dtype']}]  finished={cfg['finished']}")
        print(f"    r={a['rank']} alpha={a['alpha']} lr={a['lr']} epochs={a['epochs']} batch {a['micro_batch']}x"
              f"{cfg['accum']}={a['eff_batch']} grad_ckpt={a['grad_ckpt']} | train {cfg['n_train']} "
              f"(skipped {len(cfg['skipped_long']['train'])}), {cfg['total_steps']} steps")
        log = _jsonl(d / "train_log.jsonl")
        if log:
            first = log[: min(10, len(log))]
            last = log[-min(10, len(log)):]
            mean = lambda r: sum(x["loss"] for x in r) / len(r)  # noqa: E731
            per_epoch = {}
            for x in log:
                per_epoch.setdefault(x["epoch"], []).append(x["loss"])
            print(f"    train loss: first 10 steps {mean(first):.4f} -> last 10 steps {mean(last):.4f} | "
                  + "  ".join(f"ep{k} mean {sum(v) / len(v):.4f}" for k, v in per_epoch.items())
                  + f" | max grad norm {max(x['grad_norm'] for x in log):.2f} | steps logged {len(log)}")
        for r in _jsonl(d / "eval_log.jsonl"):
            print(f"    epoch {r['epoch']}: val loss {r['val_loss']:.4f}")
        mem = _load(d / "memory.json")
        if mem:
            print(f"    memory: peak {mem['peak_memory_gb']} GB, {mem['mean_sec_per_step']} s/step, "
                  f"longest example {mem['longest_example_tokens']} tokens, total {mem['total_minutes']} min")
        sel = _load(d / "selected.json")
        if sel:
            print(f"    selected: {sel['checkpoint']} ({sel['path']})")
            for c in sel["candidates"]:
                print(f"      {c['checkpoint']}: val full {c['full_correct']:.4f}, val loss {c['val_loss']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("filters", nargs="*", help="only runs whose name contains one of these")
    ap.add_argument("--runs-dir", default=str(RUNS_DIR))
    ap.add_argument("--checkpoints-dir", default=str(CHECKPOINT_DIR))
    args = ap.parse_args()
    show_runs(Path(args.runs_dir), args.filters)
    print()
    show_training(Path(args.checkpoints_dir))


if __name__ == "__main__":
    main()
