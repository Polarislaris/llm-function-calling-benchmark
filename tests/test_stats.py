"""McNemar, Holm, paired bootstrap, and the final comparison tables against the committed test runs.

    python tests/test_stats.py      (or: python -m pytest tests -q)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.stats import holm, interaction_ci, mcnemar_exact, paired_bootstrap  # noqa: E402


def test_mcnemar_exact():
    a = [1] * 5 + [0] * 5 + [1, 1, 0]      # 2 only-a ...
    b = [1] * 5 + [0] * 5 + [0, 0, 1]      # ... 1 only-b
    m = mcnemar_exact(a, b)
    assert (m["only_a"], m["only_b"], m["both"], m["neither"]) == (2, 1, 5, 5)
    assert abs(m["p"] - 1.0) < 1e-12        # 2 vs 1 of 3: two-sided binomial p = 1
    m = mcnemar_exact([0] * 10 + [1], [1] * 10 + [1])
    assert abs(m["p"] - 2 * 0.5 ** 10) < 1e-12
    assert mcnemar_exact([1, 0, 1], [1, 0, 1])["p"] == 1.0   # no discordant pairs


def test_holm():
    assert holm([0.01, 0.04, 0.03, 0.005]) == [0.03, 0.06, 0.06, 0.02]
    adj = holm([0.237, 1e-20, 0.371, 1e-14])
    assert abs(adj[0] - 0.474) < 1e-12 and abs(adj[2] - 0.474) < 1e-12   # monotone: 0.371 is lifted to 0.474
    assert holm([0.9, 0.8]) == [1.0, 1.0] and holm([]) == []


def test_paired_bootstrap():
    a, b = [0, 0, 1, 1] * 50, [1, 0, 1, 1] * 50
    r = paired_bootstrap(a, b)
    assert abs(r["diff"] - 0.25) < 1e-12 and r["ci"][0] < 0.25 < r["ci"][1] and r["ci"][0] > 0
    assert r == paired_bootstrap(a, b)                       # fixed seed
    same = paired_bootstrap(a, a)
    assert same["diff"] == 0 and same["ci"] == [0.0, 0.0]
    assert interaction_ci(a, a, b, b)["diff"] == 0


def test_compare_all_on_committed_runs():
    sys.path.insert(0, str(ROOT / "scripts"))
    import compare_all
    res = compare_all.compute("test", "full_correct")
    t = {(x["from"], x["to"]): x for x in res["paired_tests"]}
    assert (t[("A", "C")]["only_from"], t[("A", "C")]["only_to"]) == (23, 134)
    assert (t[("B", "D")]["only_from"], t[("B", "D")]["only_to"]) == (30, 121)
    assert abs(t[("A", "C")]["diff"] - 0.111) < 1e-9 and t[("A", "C")]["p_holm"] < 1e-10
    assert abs(t[("A", "B")]["p_holm"] - t[("C", "D")]["p_holm"]) < 1e-12 and t[("A", "B")]["p_holm"] > 0.05
    for g in res["by_group"].values():                       # every grouping partitions the test set
        assert sum(c["n"] for c in g.values()) == res["n"]
    for k, e in res["errors"].items():
        assert sum(e["category"].values()) == e["n_errors"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
