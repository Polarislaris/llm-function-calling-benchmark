"""Paired comparison of two runs: exact McNemar + 95% bootstrap CIs (10000 resamples, seed 0).
Default metric: full_correct (main). No multiple-testing correction here.

    python scripts/paired_compare.py outputs/base_val_0shot outputs/base_val_3shot [metric]
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scipy.stats import binomtest  # noqa: E402

from fc.data import read_jsonl  # noqa: E402


def main():
    a_dir, b_dir = Path(sys.argv[1]), Path(sys.argv[2])
    metric = sys.argv[3] if len(sys.argv) > 3 else "full_correct"
    a = {s["id"]: s[metric] for s in read_jsonl(a_dir / "scores.jsonl")}
    b = {s["id"]: s[metric] for s in read_jsonl(b_dir / "scores.jsonl")}
    ids = sorted(a)
    assert set(ids) == set(b), "runs must cover the same samples"
    n = len(ids)
    only_a = sum(a[i] and not b[i] for i in ids)  # right only in run 1
    only_b = sum(b[i] and not a[i] for i in ids)  # right only in run 2
    # exact McNemar = binomial test on the discordant pairs (proposal: exact when few)
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    # bootstrap the paired difference
    rng = random.Random(0)
    diffs = []
    for _ in range(10000):
        smp = [ids[rng.randrange(n)] for _ in range(n)]
        diffs.append(sum(b[i] - a[i] for i in smp) / n)
    diffs.sort()

    def acc_ci(d):
        boots = []
        for _ in range(10000):
            boots.append(sum(d[ids[rng.randrange(n)]] for _ in range(n)) / n)
        boots.sort()
        return round(sum(d.values()) / n, 4), [round(boots[249], 4), round(boots[9749], 4)]

    out = {
        "metric": metric, "n": n,
        a_dir.name: acc_ci(a), b_dir.name: acc_ci(b),
        "diff_b_minus_a": round((sum(b.values()) - sum(a.values())) / n, 4),
        "diff_95ci_bootstrap": [round(diffs[249], 4), round(diffs[9749], 4)],
        "discordant_only_a": only_a, "discordant_only_b": only_b,
        "mcnemar_exact_p": round(p, 4),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
