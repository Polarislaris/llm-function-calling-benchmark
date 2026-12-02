"""Score runs -> scores.jsonl (per sample) + summary.json (means, gold schema reference,
breakdown by #tools and #args) in each run folder.

    python scripts/score.py outputs/base_val_0shot outputs/base_val_3shot
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.data import load_split, read_jsonl  # noqa: E402
from fc.metrics import aggregate, score_one  # noqa: E402


def bucket_tools(n):
    return "1" if n == 1 else ("2-3" if n <= 3 else "4+")


def bucket_args(n):
    return "0-1" if n <= 1 else ("2" if n == 2 else "3+")


def main():
    summary = {}
    for run_dir in map(Path, sys.argv[1:]):
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        gold = {r["id"]: r for r in load_split(cfg["split"])}
        preds = read_jsonl(run_dir / "predictions.jsonl")
        rows, by_tools, by_args = [], defaultdict(list), defaultdict(list)
        for p in preds:
            g = gold[p["id"]]
            s = score_one(p["raw"], g["answer"], g["tools"])
            s["id"] = p["id"]
            rows.append(s)
            by_tools[bucket_tools(g["n_tools"])].append(s)
            by_args[bucket_args(g["n_args"])].append(s)
        agg = aggregate(rows)
        # reference: schema compliance of the gold answers themselves
        agg["gold_schema_compliant"] = aggregate(
            [score_one(json.dumps([gold[p["id"]]["answer"]]), gold[p["id"]]["answer"], gold[p["id"]]["tools"])
             for p in preds])["schema_compliant"]
        agg["by_n_tools"] = {k: {"n": len(v), "full_correct": round(aggregate(v)["full_correct"], 4)}
                             for k, v in sorted(by_tools.items())}
        agg["by_n_args"] = {k: {"n": len(v), "full_correct": round(aggregate(v)["full_correct"], 4)}
                            for k, v in sorted(by_args.items())}
        agg["hit_max_new_tokens"] = sum(p["hit_max_new_tokens"] for p in preds)
        agg["mean_prompt_tokens"] = round(sum(p["prompt_tokens"] for p in preds) / len(preds), 1)
        agg["mean_sec_per_sample"] = round(sum(p["batch_seconds"] for p in preds) / len(preds), 2)
        with open(run_dir / "scores.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for s in rows:
                f.write(json.dumps(s) + "\n")
        (run_dir / "summary.json").write_text(json.dumps(agg, indent=2))
        summary[cfg["run"]] = agg
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
