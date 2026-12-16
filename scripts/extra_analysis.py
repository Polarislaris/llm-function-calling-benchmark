"""Extra checks for the data-scale ablation that scale_analysis.py does not cover.

    python scripts/extra_analysis.py

1. Tool coverage: how many test calls use a tool that appears in each training set.
2. Seen vs unseen tools: accuracy on test requests whose tools all appear in the
   500-example set (seen) and on the rest (unseen), with a paired test for base vs n=500.
3. Never-solved core: requests wrong for the base model and at every LoRA size,
   their error type at n=12,000, and how many n=12,000 errors were already base errors.
4. Requests with 3+ calls in each training set.
5. A CSV of the never-solved wrong-value errors (reference vs prediction) for manual review.

Outputs go to outputs/comparisons/scale/. Same bootstrap settings as the rest of the project.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.data import load_split  # noqa: E402
from fc.io import read_jsonl  # noqa: E402
from fc.metrics import groups_of  # noqa: E402
from fc.paths import COMPARISON_DIR, RUNS_DIR, SPLIT_DIR  # noqa: E402
from fc.stats import mcnemar_exact, paired_bootstrap  # noqa: E402

SIZES = (500, 1000, 3000, 6000, 12000)
RUN = {"A": "base_test_0shot"} | {n: f"lora_test_0shot_n{n}" for n in SIZES} | {3000: "lora_test_0shot"}
OUT = COMPARISON_DIR / "scale"


def correct(run: str, ids: list) -> list[int]:
    by_id = {s["id"]: s["full_correct"] for s in read_jsonl(RUNS_DIR / run / "scores.jsonl")}
    return [int(by_id[i]) for i in ids]


def errors(run: str) -> dict:
    return {e["id"]: e for e in read_jsonl(RUNS_DIR / run / "errors.jsonl")}


def tools_in(rows: list[dict]) -> set:
    return {c["name"] for r in rows for c in r["answers"]}


def pct(x: list[int]) -> float:
    return round(100 * sum(x) / len(x), 1)


def main():
    test = load_split("test")
    ids = [r["id"] for r in test]
    acc = {k: correct(run, ids) for k, run in RUN.items()}
    train = {n: read_jsonl(SPLIT_DIR / "scale" / f"train_n{n}.jsonl") for n in SIZES}
    res = {}

    # 1. share of test calls whose tool was seen in training
    test_calls = [c["name"] for r in test for c in r["answers"]]
    res["tool_coverage_pct"] = {n: round(100 * sum(t in tools_in(train[n]) for t in test_calls) / len(test_calls), 1)
                                for n in SIZES}

    # 2. split the test set by whether all tools appear in the 500-example set
    seen500 = tools_in(train[500])
    seen = [j for j, r in enumerate(test) if all(c["name"] in seen500 for c in r["answers"])]
    unseen = [j for j in range(len(test)) if j not in set(seen)]
    split = {}
    for name, idx in (("seen", seen), ("unseen", unseen)):
        sub = {k: [v[j] for j in idx] for k, v in acc.items()}
        pb, mc = paired_bootstrap(sub["A"], sub[500]), mcnemar_exact(sub["A"], sub[500])
        split[name] = {"n": len(idx), "acc_pct": {str(k): pct(v) for k, v in sub.items()},
                       "base_to_500": {"diff_pt": round(100 * pb["diff"], 1),
                                       "ci_pt": [round(100 * x, 1) for x in pb["ci"]],
                                       "p_uncorrected": mc["p"]}}
    res["seen_vs_unseen_at_500"] = split

    # 3. requests that no system gets right
    never = [ids[j] for j in range(len(ids)) if not any(v[j] for v in acc.values())]
    err12, err_a = errors(RUN[12000]), errors(RUN["A"])
    res["never_solved"] = {"n": len(never),
                           "category_at_12000": dict(Counter(err12[i]["category"] for i in never)),
                           "errors_at_12000": len(err12),
                           "of_which_base_errors": sum(i in err_a for i in err12)}

    # 4. how many 3+ call requests each training set has
    res["train_requests_3plus_calls"] = {n: sum(groups_of(r)["by_n_calls"] == "3+" for r in train[n])
                                         for n in SIZES}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "extra_analysis.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    # 5. never-solved wrong-value errors, one row per differing argument
    with open(OUT / "never_solved_wrong_value.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "query", "argument", "reference", "prediction"])
        for i in never:
            e = err12[i]
            if e["category"] != "wrong_value":
                continue
            try:
                pred = json.loads(e["raw"])
            except json.JSONDecodeError:
                pred = []
            for key in dict.fromkeys(e["keys"]):          # keys look like "tool.arg"
                tool, arg = key.split(".", 1)
                ref = [c["arguments"].get(arg) for c in e["gold"] if c["name"] == tool]
                got = [c.get("arguments", {}).get(arg) for c in pred if isinstance(c, dict) and c.get("name") == tool]
                w.writerow([i, e["query"], key, json.dumps(ref), json.dumps(got)])

    print(json.dumps(res, indent=2))
    print(f"wrote {OUT / 'extra_analysis.json'} and {OUT / 'never_solved_wrong_value.csv'}")


if __name__ == "__main__":
    main()
