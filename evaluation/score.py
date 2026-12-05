"""Score runs -> scores.jsonl (per sample) + summary.json in each run folder.

summary.json: mean of every metric, 95% bootstrap CI of full-call accuracy, gold schema
compliance (reference), and full-call accuracy (with CI) by number of gold calls,
candidate tools, total gold args, and multi-call kind.

    python evaluation/score.py outputs/runs/base_val_0shot outputs/runs/base_val_3shot
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.data import load_split  # noqa: E402
from fc.io import read_jsonl, write_jsonl  # noqa: E402
from fc.metrics import GROUP_ORDER, aggregate, groups_of, score_one  # noqa: E402
from fc.prompts import target_text  # noqa: E402
from fc.stats import bootstrap_ci  # noqa: E402


def breakdowns(rows: list[dict], samples: list[dict]) -> dict:
    """{breakdown: {bucket: {n, full_correct, full_correct_ci, call_f1}}} in GROUP_ORDER order."""
    groups: dict[str, dict[str, list[dict]]] = {k: defaultdict(list) for k in GROUP_ORDER}
    for s, g in zip(rows, samples):
        for k, b in groups_of(g).items():
            if b is not None:
                groups[k][b].append(s)
    out = {}
    for k, order in GROUP_ORDER.items():
        out[k] = {}
        for b in order:
            if groups[k][b]:
                fc = [r["full_correct"] for r in groups[k][b]]
                out[k][b] = {"n": len(fc), "full_correct": round(sum(fc) / len(fc), 4),
                             "full_correct_ci": bootstrap_ci(fc),
                             "call_f1": round(aggregate(groups[k][b])["call_f1"], 4)}
    return out


def score_run(run_dir: Path) -> dict:
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    gold = {r["id"]: r for r in load_split(cfg["split"])}
    preds = read_jsonl(run_dir / "predictions.jsonl")
    missing = [p["id"] for p in preds if p["id"] not in gold]
    if missing:
        raise SystemExit(f"{run_dir}: predictions for ids not in the {cfg['split']} split "
                         f"(split file changed since this run?): {missing[:5]}")
    samples = [gold[p["id"]] for p in preds]
    rows = []
    for p, g in zip(preds, samples):
        s = score_one(p["raw"], g["answers"], g["tools"])
        rows.append({"id": p["id"], **s})

    agg = aggregate(rows)
    agg["full_correct_ci"] = bootstrap_ci([r["full_correct"] for r in rows])
    agg["complete"] = len(preds) == len(gold)   # False for --limit / unfinished runs
    # reference: schema compliance of the gold answers themselves
    agg["gold_schema_compliant"] = aggregate(
        [score_one(target_text(g), g["answers"], g["tools"]) for g in samples])["schema_compliant"]
    agg.update(breakdowns(rows, samples))
    agg["hit_max_new_tokens"] = sum(p["hit_max_new_tokens"] for p in preds)
    agg["mean_prompt_tokens"] = round(sum(p["prompt_tokens"] for p in preds) / len(preds), 1)
    agg["mean_new_tokens"] = round(sum(p["new_tokens"] for p in preds) / len(preds), 1)
    agg["mean_sec_per_sample"] = round(sum(p["batch_seconds"] for p in preds) / len(preds), 2)

    write_jsonl(run_dir / "scores.jsonl", rows)
    (run_dir / "summary.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    return agg


def main():
    summary = {}
    for run_dir in map(Path, sys.argv[1:]):
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        summary[cfg["run"]] = score_run(run_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
