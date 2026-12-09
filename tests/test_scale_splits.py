"""Nested training sets of the data-scale ablation (preprocess/make_scale_splits.py).

    python tests/test_scale_splits.py
"""
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.data import BUCKETS, norm_query  # noqa: E402
from fc.io import read_jsonl, sha256_file  # noqa: E402
from fc.paths import SPLIT_DIR  # noqa: E402

SIZES = (500, 1000, 3000, 6000, 12000)
SCALE = SPLIT_DIR / "scale"


def test_scale_splits():
    if not all((SCALE / f"train_n{n}.jsonl").exists() for n in SIZES):
        print("  (skipped: run preprocess/make_scale_splits.py first)")
        return
    sets = {n: read_jsonl(SCALE / f"train_n{n}.jsonl") for n in SIZES}
    ids = {n: {r["id"] for r in rows} for n, rows in sets.items()}
    for n in SIZES:
        assert len(sets[n]) == len(ids[n]) == n
    for small, big in zip(SIZES, SIZES[1:]):
        assert ids[small] < ids[big], f"n{small} not inside n{big}"
    assert sha256_file(SCALE / "train_n3000.jsonl") == sha256_file(SPLIT_DIR / "train.jsonl")
    held = [r for k in ("val", "test") for r in read_jsonl(SPLIT_DIR / f"{k}.jsonl")]
    held_ids, held_q = {r["id"] for r in held}, {norm_query(r["query"]) for r in held}
    big = sets[SIZES[-1]]
    assert not (ids[SIZES[-1]] & held_ids) and not ({norm_query(r["query"]) for r in big} & held_q)
    # same bucket proportions at every size (within rounding)
    ref = Counter(r["call_bucket"] for r in big)
    for n in SIZES:
        c = Counter(r["call_bucket"] for r in sets[n])
        for b in BUCKETS:
            assert abs(c[b] / n - ref[b] / SIZES[-1]) <= 1 / n, (n, b)


if __name__ == "__main__":
    test_scale_splits()
    print("ok test_scale_splits")
