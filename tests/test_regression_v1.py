"""New metrics vs the archived single-call results (old val split, CPU runs A and B).

full_correct must match the old per-sample scores exactly. Other metrics may differ only
on samples where the model output more than one call (the old lenient metrics read just
the first call; the new ones read all of them).

    python tests/test_regression_v1.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.metrics import score_one  # noqa: E402

OLD_SPLIT = ROOT / "data" / "splits_v1_single_call" / "val.jsonl"
ARCHIVE = ROOT / "outputs" / "_archive_v1_single_call"
KEYS = ("json_valid", "tool_correct", "full_correct_lenient", "arg_f1", "schema_compliant")


def _read(p):
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def _same(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) < 1e-12
    return a == b


def test_regression_on_archived_runs():
    needed = [OLD_SPLIT] + [ARCHIVE / r / f for r in ("base_val_0shot", "base_val_3shot")
                            for f in ("scores.jsonl", "predictions.jsonl", "summary.json")]
    if not all(p.exists() for p in needed):
        print("  (skipped: archived v1 split or runs not present, e.g. outputs/_archive_v1_single_call is git-ignored)")
        return
    gold = {r["id"]: r for r in _read(OLD_SPLIT)}
    for run in ("base_val_0shot", "base_val_3shot"):
        old = {s["id"]: s for s in _read(ARCHIVE / run / "scores.jsonl")}
        preds = _read(ARCHIVE / run / "predictions.jsonl")
        n_full, other_diff = 0, []
        for p in preds:
            g = gold[p["id"]]
            new = score_one(p["raw"], [g["answer"]], g["tools"])
            o = old[p["id"]]
            assert new["full_correct"] == o["full_correct"], f"{run} id {p['id']}: full_correct changed"
            n_full += new["full_correct"]
            diff = [k for k in KEYS if not _same(new[k], o[k])]
            if diff:
                assert new["n_pred_calls"] > 1, f"{run} id {p['id']}: {diff} changed on a 1-call output"
                other_diff.append((p["id"], diff))
        old_summary = json.load(open(ARCHIVE / run / "summary.json"))
        assert abs(n_full / len(preds) - old_summary["full_correct"]) < 1e-12
        print(f"  {run}: full_correct {n_full}/{len(preds)} (same as before); "
              f"other metrics differ on {len(other_diff)} multi-call outputs {other_diff}")


if __name__ == "__main__":
    test_regression_on_archived_runs()
    print("ok test_regression_on_archived_runs")
