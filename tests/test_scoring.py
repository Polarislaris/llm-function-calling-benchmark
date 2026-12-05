"""Scoring / error-breakdown scripts end to end on a fake run, and the inference helpers.
Needs data/splits (run preprocess/prepare_data.py first). No model or torch needed.

    python tests/test_scoring.py      (or: python -m pytest tests -q)
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.data import load_split  # noqa: E402
from fc.metrics import GROUP_ORDER, groups_of  # noqa: E402
from fc.paths import SPLIT_DIR  # noqa: E402
from fc.prompts import target_text  # noqa: E402


def test_groups_of():
    s = {"n_calls": 1, "n_tools": 1, "n_args": 0, "n_distinct_fns": 1}
    assert groups_of(s) == {"by_n_calls": "1", "by_n_tools": "1", "by_n_args": "0-1", "by_multi_call_kind": None}
    s = {"n_calls": 3, "n_tools": 4, "n_args": 5, "n_distinct_fns": 2}
    assert groups_of(s) == {"by_n_calls": "3+", "by_n_tools": "4+", "by_n_args": "4+",
                            "by_multi_call_kind": "mixed"}
    s = {"n_calls": 2, "n_tools": 2, "n_args": 2, "n_distinct_fns": 2}
    assert groups_of(s)["by_multi_call_kind"] == "different_fns"
    for k, order in GROUP_ORDER.items():
        assert len(order) == len(set(order))


def _fake_run(tmp: Path, rows: list[dict], raws: list[str]) -> Path:
    run = tmp / "fake_val_0shot"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"run": "fake_val_0shot", "split": "val"}))
    with open(run / "predictions.jsonl", "w") as f:
        for r, raw in zip(rows, raws):
            f.write(json.dumps({"id": r["id"], "raw": raw, "prompt_tokens": 100, "new_tokens": 20,
                                "hit_max_new_tokens": False, "batch_seconds": 1.0}) + "\n")
    return run


def test_score_and_error_breakdown_end_to_end():
    if not (SPLIT_DIR / "val.jsonl").exists():
        print("  (skipped: run preprocess/prepare_data.py first)")
        return
    from evaluation import error_breakdown, score
    val = load_split("val")
    multi = [r for r in val if r["n_calls"] >= 2][:3]
    single = [r for r in val if r["n_calls"] == 1][:3]
    rows = multi + single
    raws = [target_text(r) for r in rows]
    raws[0] = json.dumps(list(reversed(multi[0]["answers"])))   # right calls, other order -> correct
    raws[1] = json.dumps(multi[1]["answers"][:1])                # a call missing
    raws[3] = "no idea"                                          # unparseable
    with tempfile.TemporaryDirectory() as d:
        run = _fake_run(Path(d), rows, raws)
        agg = score.score_run(run)
        assert agg["n"] == 6 and abs(agg["full_correct"] - 4 / 6) < 1e-12
        assert agg["complete"] is False
        assert agg["by_n_calls"]["1"]["n"] == 3 and agg["by_n_calls"]["1"]["full_correct"] == round(2 / 3, 4)
        lo, hi = agg["full_correct_ci"]
        assert 0 <= lo <= 4 / 6 <= hi <= 1
        scores = [json.loads(x) for x in open(run / "scores.jsonl")]
        assert [s["id"] for s in scores] == [r["id"] for r in rows]

        sys.argv = ["error_breakdown.py", str(run)]
        error_breakdown.main()
        errs = {e["id"]: e for e in map(json.loads, open(run / "errors.jsonl"))}
        assert set(errs) == {rows[1]["id"], rows[3]["id"]}
        assert errs[rows[1]["id"]]["category"] == "wrong_call_count"
        assert errs[rows[3]["id"]]["category"] == "invalid_format"
        summ = json.load(open(run / "errors_summary.json"))
        assert summ["n_errors"] == 2 and summ["category"]["wrong_call_count"] == 1


def test_inference_helpers():
    from inference.run_inference import RESUME_KEYS, adapter_info, resume_conflicts, run_name
    assert run_name(None, "val", 0) == "base_val_0shot"
    assert run_name("ckpt/ep1", "test", 3) == "lora_test_3shot"
    assert run_name("ckpt/ep1", "val", 0, "ep1") == "lora_val_0shot_ep1"
    assert adapter_info(None) == {"adapter_sha256": None, "adapter_config": None, "train_config_sha256": None}
    cfg = {k: 1 for k in RESUME_KEYS}
    assert resume_conflicts(cfg, dict(cfg)) == []
    assert resume_conflicts(cfg, {**cfg, "split_sha256": 2, "max_new_tokens": 2}) == ["split_sha256", "max_new_tokens"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
