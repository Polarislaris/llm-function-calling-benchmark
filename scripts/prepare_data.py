"""Stage 1: check the raw file, clean, split, pick demos, write manifest.json.
Deterministic: rerunning gives the same file hashes.

    python scripts/prepare_data.py
"""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so "from fc ..." works when run as a script

from fc.data import (OFFICIAL_SHA256, RAW_PATH, SEED, SIZES, SPLIT_DIR, clean,  # noqa: E402
                     norm_query, select_demos, sha256_file, split, write_jsonl)


def describe(rows):
    """Per-split stats for the manifest."""
    nt = [r["n_tools"] for r in rows]
    na = [r["n_args"] for r in rows]
    return {
        "n": len(rows),
        "n_tools_mean": round(statistics.mean(nt), 3),
        "n_tools_hist": dict(sorted(Counter(nt).items())),
        "n_args_mean": round(statistics.mean(na), 3),
        "n_args_hist": dict(sorted(Counter(na).items())),
        "single_candidate_frac": round(sum(x == 1 for x in nt) / len(nt), 4),
        "gt_missing_required": sum(r["gt_missing_required"] for r in rows),
        "distinct_gt_functions": len({r["answer"]["name"] for r in rows}),
    }


def main():
    raw_sha = sha256_file(RAW_PATH)
    assert raw_sha == OFFICIAL_SHA256, f"raw file differs from official release: {raw_sha}"
    raw = json.load(open(RAW_PATH, encoding="utf-8"))
    pool, stats = clean(raw)
    splits = split(pool)

    # Stage 1 success checks: no shared queries, right sizes, gold function in tool list
    keys = {k: {norm_query(r["query"]) for r in v} for k, v in splits.items()}
    assert not (keys["train"] & keys["val"]) and not (keys["train"] & keys["test"]) \
        and not (keys["val"] & keys["test"]), "query leak across splits"
    for k, v in splits.items():
        assert len(v) == SIZES[k]
        for r in v:
            assert r["answer"]["name"] in {t["name"] for t in r["tools"]}

    demos = select_demos(splits["train"], splits["val"])  # test stays untouched

    for k, v in splits.items():
        write_jsonl(SPLIT_DIR / f"{k}.jsonl", v)
    write_jsonl(SPLIT_DIR / "fewshot_demos.jsonl", demos)

    # share of val/test answers whose function also appears in train
    train_fns = {r["answer"]["name"] for r in splits["train"]}
    overlap = {k: round(sum(r["answer"]["name"] in train_fns for r in splits[k]) / SIZES[k], 4)
               for k in ("val", "test")}

    demo_fns = {d["answer"]["name"] for d in demos}
    manifest = {
        "raw_sha256": raw_sha,
        "seed": SEED,
        "sizes": SIZES,
        "filter_stats": dict(stats),
        "split_stats": {k: describe(v) for k, v in splits.items()},
        "gt_function_seen_in_train": overlap,
        "fewshot_demo_ids": [d["id"] for d in demos],
        "fewshot_demo_roles": [d["demo_role"] for d in demos],
        # test samples using a demo's function; drop them once as a robustness check
        "samples_sharing_demo_function": {
            k: [r["id"] for r in splits[k] if r["answer"]["name"] in demo_fns] for k in ("val", "test")},
        "files_sha256": {f"{k}.jsonl": sha256_file(SPLIT_DIR / f"{k}.jsonl")
                         for k in ("train", "val", "test", "fewshot_demos")},
    }
    with open(SPLIT_DIR / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
