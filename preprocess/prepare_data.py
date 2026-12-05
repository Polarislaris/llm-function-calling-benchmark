"""Stage 1: check the raw file, clean, split (stratified by calls per answer), pick demos,
write data/splits/{train,val,test,fewshot_demos}.jsonl + manifest.json.
Deterministic: rerunning gives the same file hashes.

    python preprocess/prepare_data.py
"""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so "from fc ..." works when run as a script

from fc.data import (BUCKETS, RAW_CONTENT_SHA256, SEED, SIZES, SPLITS, call_bucket,  # noqa: E402
                     clean, norm_query, quotas, raw_bucket_shares, select_demos, split, tool_params)
from fc.io import content_sha256, sha256_file, write_jsonl  # noqa: E402
from fc.paths import RAW_PATH, SPLIT_DIR  # noqa: E402


def describe(rows: list[dict]) -> dict:
    """Per-split stats for the manifest."""
    nc = [r["n_calls"] for r in rows]
    nt = [r["n_tools"] for r in rows]
    na = [r["n_args"] for r in rows]
    multi = [r for r in rows if r["n_calls"] > 1]
    kinds = Counter("same_fn" if r["n_distinct_fns"] == 1
                    else "different_fns" if r["n_distinct_fns"] == r["n_calls"] else "mixed"
                    for r in multi)
    return {
        "n": len(rows),
        "call_bucket_counts": {b: sum(r["call_bucket"] == b for r in rows) for b in BUCKETS},
        "n_calls_mean": round(statistics.mean(nc), 3),
        "n_calls_hist": dict(sorted(Counter(nc).items())),
        "multi_call_kinds": dict(sorted(kinds.items())),
        "n_tools_mean": round(statistics.mean(nt), 3),
        "n_tools_hist": dict(sorted(Counter(nt).items())),
        "n_args_mean": round(statistics.mean(na), 3),
        "n_args_hist": dict(sorted(Counter(na).items())),
        "single_candidate_frac": round(sum(x == 1 for x in nt) / len(nt), 4),
        "gt_missing_required": sum(r["gt_missing_required"] for r in rows),
        "distinct_gt_functions": len({c["name"] for r in rows for c in r["answers"]}),
    }


def build(raw: list[dict]):
    shares = raw_bucket_shares(raw)
    pool, stats, dropped = clean(raw)
    splits = split(pool, shares)
    demos = select_demos(splits["train"], splits["val"] + splits["test"])
    return shares, pool, stats, dropped, splits, demos


def check(splits: dict, shares: dict, demos: list[dict]) -> dict:
    """Stage 1 success checks (proposal) plus the multi-call ones. Returns the quotas."""
    q = {k: quotas(SIZES[k], shares) for k in SPLITS}
    for k in SPLITS:
        rows = splits[k]
        assert len(rows) == SIZES[k], f"{k}: {len(rows)} rows, want {SIZES[k]}"
        got = Counter(r["call_bucket"] for r in rows)
        assert all(got[b] == q[k][b] for b in BUCKETS), f"{k}: buckets {dict(got)} != quotas {q[k]}"
        for r in rows:
            names = {t["name"] for t in r["tools"]}
            for c in r["answers"]:
                assert c["name"] in names, f"id {r['id']}: {c['name']} not in tool list"
                assert set(c["arguments"]) <= set(tool_params(r["tools"], c["name"])), \
                    f"id {r['id']}: arg not in schema"
    keys = {k: {norm_query(r["query"]) for r in v} for k, v in splits.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not (keys[a] & keys[b]), f"query leak between {a} and {b}"
    held_out_fns = {c["name"] for k in ("val", "test") for r in splits[k] for c in r["answers"]}
    demo_fns = {c["name"] for d in demos for c in d["answers"]}
    assert not (demo_fns & held_out_fns), f"demo function in val/test answers: {demo_fns & held_out_fns}"
    train_ids = {r["id"] for r in splits["train"]}
    assert all(d["id"] in train_ids for d in demos), "demo not from train"
    return q


def main():
    file_sha = sha256_file(RAW_PATH)
    raw = json.load(open(RAW_PATH, encoding="utf-8"))
    content_sha = content_sha256(raw)
    assert content_sha == RAW_CONTENT_SHA256, \
        f"raw content differs from the expected xLAM-60k release: {content_sha}"

    shares, pool, stats, dropped, splits, demos = build(raw)
    q = check(splits, shares, demos)

    # determinism: a second, independent pass must give the same splits and demos
    _, _, _, _, splits2, demos2 = build(raw)
    assert all([r["id"] for r in splits[k]] == [r["id"] for r in splits2[k]] for k in SPLITS)
    assert [d["id"] for d in demos] == [d["id"] for d in demos2]

    for k in SPLITS:
        write_jsonl(SPLIT_DIR / f"{k}.jsonl", splits[k])
    write_jsonl(SPLIT_DIR / "fewshot_demos.jsonl", demos)

    # share of val/test gold calls whose function also appears in train
    train_fns = {c["name"] for r in splits["train"] for c in r["answers"]}
    seen = {}
    for k in ("val", "test"):
        calls = [c for r in splits[k] for c in r["answers"]]
        seen[k] = round(sum(c["name"] in train_fns for c in calls) / len(calls), 4)

    manifest = {
        "raw_file_sha256": file_sha,
        "raw_content_sha256": content_sha,
        "seed": SEED,
        "sizes": SIZES,
        "stratify_by": "calls per answer, buckets " + "/".join(BUCKETS),
        "raw_bucket_shares": {b: round(shares[b], 6) for b in BUCKETS},
        "quotas": q,
        "filter_stats": stats,
        "dropped_ids": dropped,
        "pool_bucket_counts": {b: sum(call_bucket(len(s["answers"])) == b for s in pool) for b in BUCKETS},
        "split_stats": {k: describe(v) for k, v in splits.items()},
        "gt_calls_function_seen_in_train": seen,
        "fewshot_demo_ids": [d["id"] for d in demos],
        "fewshot_demo_roles": [d["demo_role"] for d in demos],
        "fewshot_demo_functions": [[c["name"] for c in d["answers"]] for d in demos],
        "files_sha256": {f"{k}.jsonl": sha256_file(SPLIT_DIR / f"{k}.jsonl")
                         for k in (*SPLITS, "fewshot_demos")},
    }
    with open(SPLIT_DIR / "manifest.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(json.dumps({k: manifest[k] for k in ("filter_stats", "quotas", "fewshot_demo_ids",
                                               "fewshot_demo_roles", "files_sha256")}, indent=2))


if __name__ == "__main__":
    main()
