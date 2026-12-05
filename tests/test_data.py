"""Cleaning, stratified split and few-shot demo rules.

    python tests/test_data.py      (or: python -m pytest tests -q)
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.data import (BUCKETS, SIZES, call_bucket, canon_answers, clean, norm_query,  # noqa: E402
                     quotas, select_demos, split)
from fc.paths import SPLIT_DIR  # noqa: E402

T = [{"name": "f", "description": "", "parameters": {"a": {"type": "int", "description": ""}}},
     {"name": "g", "description": "", "parameters": {"s": {"type": "str", "description": ""}}}]
SHARES_XLAM = {"1": 28461 / 60000, "2": 25422 / 60000, "3": 4697 / 60000,
               "4": 1056 / 60000, "5+": 364 / 60000}


def _raw(i, q, answers, tools=T):
    return {"id": i, "query": q, "answers": json.dumps(answers), "tools": json.dumps(tools)}


def f(a):
    return {"name": "f", "arguments": {"a": a}}


def g(s):
    return {"name": "g", "arguments": {"s": s}}


def test_clean_keeps_multi_call_and_filters():
    raw = [
        _raw(0, "Q one", [f(1)]),
        _raw(1, "q  ONE ", [f(1)]),                       # same query as 0 -> dedup
        _raw(2, "two", [f(1), f(2)]),                      # parallel multi-call -> kept
        _raw(3, "three", [f(1)], T + T),                   # two tools share a name
        _raw(4, "four", [f(1), {"name": "g", "arguments": {"zz": 1}}]),  # 2nd call: arg not in schema
        _raw(5, "five", [f(1), f(1)]),                     # identical calls
        _raw(6, "six", [g("<first_cursor>")]),             # placeholder value
        _raw(7, "seven", [f(1), g("x")]),
        _raw(8, "Seven", [g("x"), f(1)]),                  # same call set, other order -> plain dup
        _raw(9, "nine", [f(1)]),
        _raw(10, "Nine", [f(2)]),                          # same query, different answer -> both out
        _raw(11, "eleven", []),                            # no call
        _raw(12, "twelve", [{"name": "h", "arguments": {}}]),  # function not in tools
    ]
    pool, st, dropped = clean(raw)
    assert [s["id"] for s in pool] == [0, 2, 7]
    assert pool[1]["answers"] == [f(1), f(2)]             # xLAM order kept
    assert st["drop_duplicate_query"] == 2 and st["drop_conflicting_duplicate_query"] == 2
    assert st["drop_duplicate_tool_name"] == 1 and st["drop_arg_not_in_schema"] == 1
    assert st["drop_identical_calls"] == 1 and st["drop_placeholder_value"] == 1
    assert st["drop_no_call"] == 1 and st["drop_gt_not_in_tools"] == 1
    assert st["clean_pool"] == 3 and "drop_not_single_call" not in st
    assert dropped == {"drop_identical_calls": [5], "drop_placeholder_value": [6]}
    assert norm_query("  A\tb ") == "a b"


def test_canon_answers_ignores_order_keeps_types():
    assert canon_answers([f(1), g("x")]) == canon_answers([g("x"), f(1)])
    assert canon_answers([f(1)]) != canon_answers([f(1.0)])
    assert canon_answers([f(1)]) != canon_answers([f("1")])


def test_quotas_match_design_table():
    assert quotas(3000, SHARES_XLAM) == {"1": 1423, "2": 1271, "3": 235, "4": 53, "5+": 18}
    assert quotas(300, SHARES_XLAM) == {"1": 142, "2": 127, "3": 24, "4": 5, "5+": 2}
    assert quotas(1000, SHARES_XLAM) == {"1": 474, "2": 424, "3": 78, "4": 18, "5+": 6}
    for n in (1, 7, 99, 1234):
        assert sum(quotas(n, SHARES_XLAM).values()) == n


def test_split_is_stratified_disjoint_and_deterministic():
    pool = []
    for i in range(400):
        n = [1, 1, 1, 2, 2, 3, 4, 6][i % 8]
        pool.append({"id": i, "query": f"q{i}", "tools": T, "answers": [f(i * 10 + k) for k in range(n)]})
    shares = {"1": 0.4, "2": 0.3, "3": 0.15, "4": 0.1, "5+": 0.05}
    sizes = {"train": 100, "val": 20, "test": 40}
    a, b = split(pool, shares, sizes=sizes), split(pool, shares, sizes=sizes)
    for k, n in sizes.items():
        assert len(a[k]) == n
        assert Counter(r["call_bucket"] for r in a[k]) == Counter(
            {bk: v for bk, v in quotas(n, shares).items() if v})
        assert [r["id"] for r in a[k]] == [r["id"] for r in b[k]]
    ids = [set(r["id"] for r in a[k]) for k in sizes]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    r = a["train"][0]
    assert r["n_calls"] == len(r["answers"]) and r["call_bucket"] == call_bucket(r["n_calls"])
    assert r["n_args"] == sum(len(c["arguments"]) for c in r["answers"])


def _sample(i, answers, tools, query=None):
    from fc.data import annotate
    return annotate({"id": i, "query": query or f"query {i}", "tools": tools, "answers": answers})


def test_select_demos_rules_and_ban():
    t3 = [{"name": n, "parameters": {"s": {"type": "str"}, "k": {"type": "int, optional"}}}
          for n in ("p", "q", "r")]
    tn = [{"name": "num", "parameters": {"x": {"type": "int"}}}]
    train = [
        _sample(1, [{"name": "p", "arguments": {"s": "a"}}], t3),                        # D1, but p banned
        _sample(2, [{"name": "q", "arguments": {"s": "a"}}], t3),                        # D1
        _sample(3, [{"name": "num", "arguments": {"x": 1}}, {"name": "num", "arguments": {"x": 2}}], tn),  # D2
        _sample(4, [{"name": "r", "arguments": {"s": "a"}}, {"name": "p", "arguments": {"s": "b"}}], t3),  # D3 but p banned
        _sample(5, [{"name": "r", "arguments": {"s": "a"}}, {"name": "q", "arguments": {"s": "b"}}], t3),  # D3 but q used by D1
    ]
    held_out = [_sample(9, [{"name": "p", "arguments": {"s": "z"}}], t3)]
    try:
        select_demos(train, held_out)
        raise AssertionError("expected: no D3 candidate left")
    except ValueError as e:
        assert "D3" in str(e)
    t4 = t3 + [{"name": "u", "parameters": {"s": {"type": "str"}}}]
    train.append(_sample(6, [{"name": "r", "arguments": {"s": "a"}}, {"name": "u", "arguments": {"s": "b"}}], t4))
    demos = select_demos(train, held_out)
    assert [d["id"] for d in demos] == [2, 3, 6]
    assert [d["demo_role"] for d in demos] == ["D1_select_among_many", "D2_parallel_same_fn",
                                              "D3_multiple_fns_omit_optional"]


def test_written_splits():
    """Checks on data/splits as written by preprocess/prepare_data.py (skipped if not built)."""
    if not (SPLIT_DIR / "manifest.json").exists():
        print("  (skipped: run preprocess/prepare_data.py first)")
        return
    man = json.load(open(SPLIT_DIR / "manifest.json", encoding="utf-8"))
    rows = {k: [json.loads(x) for x in open(SPLIT_DIR / f"{k}.jsonl", encoding="utf-8")] for k in SIZES}
    for k, n in SIZES.items():
        assert len(rows[k]) == n
        got = Counter(r["call_bucket"] for r in rows[k])
        assert {b: got[b] for b in BUCKETS} == man["quotas"][k]
    q = {k: {norm_query(r["query"]) for r in v} for k, v in rows.items()}
    assert not (q["train"] & q["val"]) and not (q["train"] & q["test"]) and not (q["val"] & q["test"])
    demos = [json.loads(x) for x in open(SPLIT_DIR / "fewshot_demos.jsonl", encoding="utf-8")]
    held = {c["name"] for k in ("val", "test") for r in rows[k] for c in r["answers"]}
    assert not ({c["name"] for d in demos for c in d["answers"]} & held)
    assert {d["id"] for d in demos} <= {r["id"] for r in rows["train"]}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
