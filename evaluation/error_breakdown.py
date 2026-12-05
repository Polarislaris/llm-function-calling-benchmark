"""Put each miss (full_correct = False) into one error type -> errors.jsonl + errors_summary.json.
Run score.py first. Types and their order: see fc/errors.py.

    python evaluation/error_breakdown.py outputs/runs/base_val_0shot outputs/runs/base_val_3shot
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.data import load_split  # noqa: E402
from fc.errors import CATEGORIES, classify  # noqa: E402
from fc.io import read_jsonl, write_jsonl  # noqa: E402
from fc.metrics import GROUP_ORDER, groups_of  # noqa: E402


def main():
    for run_dir in map(Path, sys.argv[1:]):
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        gold = {r["id"]: r for r in load_split(cfg["split"])}
        scores = {s["id"]: s for s in read_jsonl(run_dir / "scores.jsonl")}
        cats, details = Counter(), Counter()
        by_calls: dict[str, Counter] = defaultdict(Counter)
        rows = []
        for p in read_jsonl(run_dir / "predictions.jsonl"):
            s, g = scores[p["id"]], gold[p["id"]]
            if s["full_correct"]:
                continue
            category, detail, keys = classify(p["raw"], g, s)
            cats[category] += 1
            details[detail] += 1
            by_calls[groups_of(g)["by_n_calls"]][category] += 1
            rows.append({"id": p["id"], "category": category, "detail": detail, "keys": keys,
                         "n_calls": g["n_calls"], "n_pred_calls": s["n_pred_calls"],
                         "raw": p["raw"], "gold": g["answers"], "query": g["query"]})
        write_jsonl(run_dir / "errors.jsonl", rows)
        summary = {
            "n_errors": len(rows),
            "category": {k: cats[k] for k in CATEGORIES},
            "detail": dict(details.most_common()),
            "category_by_gold_calls": {b: {k: by_calls[b][k] for k in CATEGORIES}
                                       for b in GROUP_ORDER["by_n_calls"] if b in by_calls},
        }
        (run_dir / "errors_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"== {cfg['run']}  failed={len(rows)}")
        for k in CATEGORIES:
            print(f"  {k:20s} {cats[k]}")
        print("  detail:", summary["detail"])


if __name__ == "__main__":
    main()
