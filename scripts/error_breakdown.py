"""Put each miss (full_correct = False) into one error type -> errors.jsonl. Run score.py first.

"category" = the proposal's 5 types:
  invalid_format      raw output is not a valid JSON array with one call
  wrong_tool          picked the wrong function
  missing_argument    left out an arg the answer has
  extra_argument      added an arg the answer doesn't have
  wrong_value         an arg has the wrong value
"detail" = finer type, checked in this order (for invalid_format it describes the
content after fixing the JSON; "content_ok" = call itself was right):
  wrong_tool, missing_arg,
  extra_arg_default   added an arg, and its value is just the default
  extra_arg_other     added some other arg
  type_only           right value, wrong type (5.0 vs 5, "5" vs 5)
  wrong_value         anything else

    python scripts/error_breakdown.py outputs/base_val_0shot outputs/base_val_3shot
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.data import load_split, read_jsonl  # noqa: E402
from fc.parse import lenient_parse  # noqa: E402


TO_PROPOSAL = {"unparseable": "invalid_format", "wrong_tool": "wrong_tool",
               "missing_arg": "missing_argument", "extra_arg_default": "extra_argument",
               "extra_arg_other": "extra_argument", "type_only": "wrong_value",
               "wrong_value": "wrong_value"}


def loose_eq(a, b):
    # same number regardless of int/float/str (bools excluded)
    if a == b and type(a) is type(b):
        return True
    try:
        return float(a) == float(b) and not isinstance(a, bool) and not isinstance(b, bool)
    except (TypeError, ValueError):
        return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) \
            and all(loose_eq(x, y) for x, y in zip(a, b))


def categorize(raw, sample):
    """-> (detail type, args involved)"""
    gold = sample["answer"]
    call, _ = lenient_parse(raw)
    if call is None:
        return "unparseable", []
    if call["name"] != gold["name"]:
        return "wrong_tool", []
    params = next(t for t in sample["tools"] if t["name"] == gold["name"]).get("parameters") or {}
    p, g = call["arguments"], gold["arguments"]
    missing = [k for k in g if k not in p]
    extra = [k for k in p if k not in g]
    diff = [k for k in g if k in p and json.dumps(p[k], sort_keys=True) != json.dumps(g[k], sort_keys=True)]
    if missing:
        return "missing_arg", missing
    if extra:
        if all(isinstance(params.get(k), dict) and "default" in params[k]
               and loose_eq(p[k], params[k]["default"]) for k in extra) and not diff:
            return "extra_arg_default", extra
        return "extra_arg_other", extra
    if diff and all(loose_eq(p[k], g[k]) for k in diff):
        return "type_only", diff
    return "wrong_value", diff


def main():
    for run_dir in map(Path, sys.argv[1:]):
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        gold = {r["id"]: r for r in load_split(cfg["split"])}
        scores = {s["id"]: s for s in read_jsonl(run_dir / "scores.jsonl")}
        cats, details = Counter(), Counter()
        rows = []
        for p in read_jsonl(run_dir / "predictions.jsonl"):
            s = scores[p["id"]]
            if s["full_correct"]:
                continue
            if s["full_correct_lenient"]:
                d, keys = "content_ok", []
            else:
                d, keys = categorize(p["raw"], gold[p["id"]])
            c = "invalid_format" if not s["json_valid"] else TO_PROPOSAL[d]
            cats[c] += 1
            details[d] += 1
            rows.append({"id": p["id"], "category": c, "detail": d, "keys": keys, "raw": p["raw"],
                         "gold": gold[p["id"]]["answer"], "query": gold[p["id"]]["query"]})
        with open(run_dir / "errors.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"== {cfg['run']}  failed={len(rows)}")
        for k, v in cats.most_common():
            print(f"  {k:20s} {v}")
        print("  detail:", dict(details.most_common()))


if __name__ == "__main__":
    main()
