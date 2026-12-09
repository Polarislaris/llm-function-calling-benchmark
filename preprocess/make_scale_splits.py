"""Nested training sets for the data-scale ablation: 500 ⊂ 1000 ⊂ 3000 ⊂ 6000 ⊂ 12000.

    python preprocess/make_scale_splits.py

- 3000 is the main experiment's train split (data/splits/train.jsonl), unchanged.
- 500 and 1000 are subsets of it; 6000 and 12000 add new samples from the clean pool.
- Every size is stratified by calls per answer with the same quotas as the main split
  (buckets 1/2/3/4/5+, shares of the raw data, largest-remainder rounding), so the
  1 / 2 / 3+ call proportions are the same at every size.
- Nesting: within each bucket, one fixed shuffle (seed 42) of the train samples gives the
  smaller sets as prefixes; one fixed shuffle of the unused pool samples gives the extra ones.
- New samples never come from val / test (and the pool has no duplicate queries, so no
  val / test query can appear in any training set). val, test and the 3 demos are untouched.

Writes data/splits/scale/train_n{N}.jsonl (N = 500 ... 12000) + manifest.json.
Needs the raw file (data/raw/); deterministic: rerunning gives the same file hashes.
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.data import (BUCKETS, RAW_CONTENT_SHA256, SEED, SPLITS, annotate, call_bucket,  # noqa: E402
                     clean, norm_query, quotas, raw_bucket_shares)
from fc.io import content_sha256, read_jsonl, sha256_file, write_jsonl  # noqa: E402
from fc.paths import RAW_PATH, SPLIT_DIR  # noqa: E402

SCALE_DIR = SPLIT_DIR / "scale"
SCALE_SIZES = (500, 1000, 3000, 6000, 12000)
BASE = 3000          # = the main train split


def build(raw: list[dict], train: list[dict], held_out_ids: set) -> dict[int, list[dict]]:
    shares = raw_bucket_shares(raw)
    pool, _, _ = clean(raw)
    q = {n: quotas(n, shares) for n in SCALE_SIZES}
    for small, big in zip(SCALE_SIZES, SCALE_SIZES[1:]):
        assert all(q[small][b] <= q[big][b] for b in BUCKETS), f"quotas not nested: {small} -> {big}"
    got = Counter(r["call_bucket"] for r in train)
    assert all(got[b] == q[BASE][b] for b in BUCKETS), "train split does not match the 3000 quotas"

    train_ids = {r["id"] for r in train}
    by_id = {s["id"]: s for s in pool}
    assert train_ids <= set(by_id), "train split is not part of the clean pool"
    train_by_b, extra_by_b = defaultdict(list), defaultdict(list)
    for r in sorted(train, key=lambda r: r["id"]):
        train_by_b[r["call_bucket"]].append(r)
    for s in pool:                          # pool is sorted by id
        if s["id"] not in train_ids and s["id"] not in held_out_ids:
            extra_by_b[call_bucket(len(s["answers"]))].append(s)

    rng = random.Random(SEED)
    order = {}
    for b in BUCKETS:                       # fixed order -> same rng sequence every run
        t, e = train_by_b[b][:], extra_by_b[b][:]
        rng.shuffle(t)
        rng.shuffle(e)
        need = q[SCALE_SIZES[-1]][b] - q[BASE][b]
        if len(e) < need:
            raise ValueError(f"bucket {b}: need {need} new samples, pool has {len(e)}")
        order[b] = t + [annotate(s) for s in e[:need]]   # first q[BASE][b] are the train ones
    out = {}
    for n in SCALE_SIZES:
        rows = [r for b in BUCKETS for r in order[b][: q[n][b]]]
        out[n] = sorted(rows, key=lambda r: r["id"])
    return out


def main():
    raw = json.load(open(RAW_PATH, encoding="utf-8"))
    assert content_sha256(raw) == RAW_CONTENT_SHA256, "raw content differs from the expected xLAM-60k release"
    train = read_jsonl(SPLIT_DIR / "train.jsonl")
    held = {k: read_jsonl(SPLIT_DIR / f"{k}.jsonl") for k in ("val", "test")}
    held_out_ids = {r["id"] for v in held.values() for r in v}
    sets = build(raw, train, held_out_ids)

    # checks
    ids = {n: [r["id"] for r in rows] for n, rows in sets.items()}
    for n in SCALE_SIZES:
        assert len(ids[n]) == n == len(set(ids[n])), f"n{n}: wrong size or duplicate ids"
    for small, big in zip(SCALE_SIZES, SCALE_SIZES[1:]):
        assert set(ids[small]) <= set(ids[big]), f"n{small} is not inside n{big}"
    assert ids[BASE] == [r["id"] for r in train], "n3000 differs from the main train split"
    held_q = {norm_query(r["query"]) for v in held.values() for r in v}
    for n in SCALE_SIZES:
        assert not ({norm_query(r["query"]) for r in sets[n]} & held_q), f"n{n}: query overlaps val/test"
    assert build(raw, train, held_out_ids) == sets, "not deterministic"

    SCALE_DIR.mkdir(parents=True, exist_ok=True)
    for n in SCALE_SIZES:
        write_jsonl(SCALE_DIR / f"train_n{n}.jsonl", sets[n])
    assert sha256_file(SCALE_DIR / f"train_n{BASE}.jsonl") == sha256_file(SPLIT_DIR / "train.jsonl"), \
        "train_n3000.jsonl is not byte-identical to train.jsonl"

    def counts(rows):
        c = Counter(r["call_bucket"] for r in rows)
        return {"1": c["1"], "2": c["2"], "3+": c["3"] + c["4"] + c["5+"],
                "by_bucket": {b: c[b] for b in BUCKETS}}

    manifest = {
        "sizes": list(SCALE_SIZES),
        "seed": SEED,
        "nested": "500 ⊂ 1000 ⊂ 3000 ⊂ 6000 ⊂ 12000; n3000 = data/splits/train.jsonl",
        "stratify_by": "calls per answer, buckets " + "/".join(BUCKETS) + " (same quotas as the main split)",
        "source": "500/1000: subsets of train; 6000/12000: train + new samples from the clean pool "
                  "(never val/test ids; pool has no duplicate queries)",
        "call_counts": {f"n{n}": counts(sets[n]) for n in SCALE_SIZES},
        "new_samples_vs_train": {f"n{n}": max(0, n - BASE) for n in SCALE_SIZES},
        "files_sha256": {f"train_n{n}.jsonl": sha256_file(SCALE_DIR / f"train_n{n}.jsonl") for n in SCALE_SIZES},
        "base_files_sha256": {f"{k}.jsonl": sha256_file(SPLIT_DIR / f"{k}.jsonl") for k in SPLITS},
    }
    with open(SCALE_DIR / "manifest.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")
    for n in SCALE_SIZES:
        c = manifest["call_counts"][f"n{n}"]
        print(f"train_n{n:<6} 1-call {c['1']:>5}  2-call {c['2']:>5}  3+-call {c['3+']:>5}   "
              f"-> {(SCALE_DIR / f'train_n{n}.jsonl').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
