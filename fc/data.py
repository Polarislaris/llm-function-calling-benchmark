"""Raw xLAM-60k -> clean single-turn pool (one or more calls per answer)
-> train/val/test stratified by number of calls -> 3 few-shot demos.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict

# re-exported so older scripts keep working with `from fc.data import ...`
from .io import content_sha256, read_jsonl, sha256_file, write_jsonl  # noqa: F401
from .paths import RAW_PATH, SPLIT_DIR  # noqa: F401

# File hash of the official HF release. Kept for reference only: copies with other
# whitespace/escaping have a different file hash but the same content.
OFFICIAL_SHA256 = "4ef5c6f0dc552f2231f93f5853a9ef431e9e806d7aa514d0f6b615606ce576c6"
# Hash of the parsed content (fc.io.content_sha256). This is what prepare_data.py checks.
RAW_CONTENT_SHA256 = "a91e188f75e20127d0cd41dd245f4ff8bd37497a44235da86c93eb7fddbe9d21"

SEED = 42
SIZES = {"train": 3000, "val": 300, "test": 1000}
SPLITS = ("train", "val", "test")
BUCKETS = ("1", "2", "3", "4", "5+")

# An argument value that stands for another call's output (e.g. "<first_cursor>",
# "next_cursor_value"). Such a call depends on an earlier one and its gold value can't be produced.
PLACEHOLDER = re.compile(
    r"^<[^<>]+>$|cursor_value|next_cursor|_from_previous|previous_|result_of|placeholder", re.I)


# ---------------------------------------------------------------- small helpers
def norm_query(q: str) -> str:
    """Lowercase + squash spaces. Two queries with the same key count as duplicates."""
    return re.sub(r"\s+", " ", q.strip().lower())


def is_optional(spec: dict) -> bool:
    """xLAM has no 'required' field. A param is optional if its type says 'optional' or it has a default."""
    return "optional" in str(spec.get("type", "")).lower() or "default" in spec


def call_bucket(n: int) -> str:
    return str(n) if n <= 4 else "5+"


def canon_call(c: dict) -> str:
    """One call as a canonical string: keys sorted, types kept (5, "5" and 5.0 differ)."""
    return json.dumps({"name": c["name"], "arguments": c["arguments"]}, sort_keys=True, ensure_ascii=False)


def canon_answers(calls: list[dict]) -> str:
    """A list of calls as a canonical string, ignoring call order."""
    return json.dumps(sorted(canon_call(c) for c in calls), ensure_ascii=False)


def _strings(v):
    """Every string inside a JSON value."""
    if isinstance(v, str):
        yield v
    elif isinstance(v, list):
        for x in v:
            yield from _strings(x)
    elif isinstance(v, dict):
        for x in v.values():
            yield from _strings(x)


def has_placeholder(calls: list[dict]) -> bool:
    return any(PLACEHOLDER.search(s) for c in calls for s in _strings(c["arguments"]))


def tool_params(tools: list[dict], name: str) -> dict:
    tool = next(t for t in tools if t.get("name") == name)
    params = tool.get("parameters") or {}
    return params if isinstance(params, dict) else {}


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


# ---------------------------------------------------------------- cleaning
FILTER_KEYS = (
    "drop_unparseable",          # answers / tools not valid JSON lists
    "drop_no_call",              # answers is an empty list
    "drop_duplicate_tool_name",  # two tools share a name: the answer is ambiguous
    "drop_gt_not_in_tools",      # a call uses a function that isn't in the tool list
    "drop_bad_arguments",        # a call or its arguments / the tool's parameters aren't dicts
    "drop_arg_not_in_schema",    # a call uses a param the tool doesn't have
    "drop_identical_calls",      # the same call twice in one answer (label noise)
    "drop_placeholder_value",    # an argument is a placeholder for another call's output
)


def _check_record(r: dict):
    """-> (reason, None) to drop, or (None, sample) to keep."""
    try:
        answers = json.loads(r["answers"])
        tools = json.loads(r["tools"])
    except (json.JSONDecodeError, TypeError):
        return "drop_unparseable", None
    if not isinstance(answers, list) or not isinstance(tools, list) \
            or not all(isinstance(t, dict) for t in tools):
        return "drop_unparseable", None
    if not answers:
        return "drop_no_call", None
    names = [t.get("name") for t in tools]
    if len(names) != len(set(names)):
        return "drop_duplicate_tool_name", None
    calls = []
    for c in answers:
        if not isinstance(c, dict) or c.get("name") not in names:
            return ("drop_gt_not_in_tools" if isinstance(c, dict) else "drop_bad_arguments"), None
        args = c.get("arguments")
        params = next(t for t in tools if t.get("name") == c["name"]).get("parameters") or {}
        if not isinstance(args, dict) or not isinstance(params, dict):
            return "drop_bad_arguments", None
        if set(args) - set(params):
            return "drop_arg_not_in_schema", None
        calls.append({"name": c["name"], "arguments": args})
    if len({canon_call(c) for c in calls}) < len(calls):
        return "drop_identical_calls", None
    if has_placeholder(calls):
        return "drop_placeholder_value", None
    return None, {"id": r["id"], "query": r["query"], "tools": tools, "answers": calls}


def clean(raw: list[dict]) -> tuple[list[dict], dict, dict]:
    """Filter in a fixed order, then dedup by query.

    Returns (pool, stats, dropped_ids). Answers keep any number of calls (>= 1), in xLAM order.
    """
    stats = {"raw": len(raw), **{k: 0 for k in FILTER_KEYS}}
    dropped = {"drop_identical_calls": [], "drop_placeholder_value": []}
    kept = []
    for r in raw:
        reason, s = _check_record(r)
        if reason:
            stats[reason] += 1
            if reason in dropped:
                dropped[reason].append(r["id"])
        else:
            kept.append(s)
    stats["after_validity_filters"] = len(kept)

    # Dedup by normalized query. Copies whose answers differ (as call sets, order ignored):
    # drop the whole group, since we can't tell which label is right. Otherwise keep the lowest id.
    groups: dict[str, list[dict]] = defaultdict(list)
    for s in kept:
        groups[norm_query(s["query"])].append(s)
    stats["drop_duplicate_query"] = 0
    stats["drop_conflicting_duplicate_query"] = 0
    pool = []
    for items in groups.values():
        if len({canon_answers(s["answers"]) for s in items}) > 1:
            stats["drop_conflicting_duplicate_query"] += len(items)
            continue
        items.sort(key=lambda s: s["id"])
        pool.append(items[0])
        stats["drop_duplicate_query"] += len(items) - 1
    pool.sort(key=lambda s: s["id"])
    stats["clean_pool"] = len(pool)
    return pool, stats, dropped


# ---------------------------------------------------------------- stratified split
def raw_bucket_shares(raw: list[dict]) -> dict[str, float]:
    """Share of each calls-per-answer bucket in the raw data (before any filter).
    Records whose answers can't be parsed count as bucket "1" (there are none in xLAM-60k)."""
    hist = Counter()
    for r in raw:
        try:
            n = len(json.loads(r["answers"]))
        except (json.JSONDecodeError, TypeError):
            n = 1
        hist[call_bucket(max(n, 1))] += 1
    return {b: hist[b] / len(raw) for b in BUCKETS}


def quotas(n: int, shares: dict[str, float]) -> dict[str, int]:
    """Largest-remainder rounding: per-bucket counts that sum exactly to n."""
    exact = {b: n * shares[b] for b in BUCKETS}
    q = {b: int(exact[b]) for b in BUCKETS}
    for b in sorted(BUCKETS, key=lambda b: (-(exact[b] - q[b]), BUCKETS.index(b)))[: n - sum(q.values())]:
        q[b] += 1
    return q


def annotate(s: dict) -> dict:
    """Add the counts used for breakdowns and demo rules."""
    calls = s["answers"]
    out = dict(s)
    out["n_calls"] = len(calls)
    out["call_bucket"] = call_bucket(len(calls))
    out["n_tools"] = len(s["tools"])
    out["n_args"] = sum(len(c["arguments"]) for c in calls)
    out["n_distinct_fns"] = len({c["name"] for c in calls})
    # gold skips a required param (data noise; never used as a demo)
    out["gt_missing_required"] = any(
        isinstance(v, dict) and not is_optional(v) and p not in c["arguments"]
        for c in calls for p, v in tool_params(s["tools"], c["name"]).items())
    return out


def split(pool: list[dict], shares: dict[str, float], seed: int = SEED,
          sizes: dict[str, int] = SIZES) -> dict[str, list[dict]]:
    """Within each bucket: shuffle once with the seed, then cut train / val / test by quota.
    The pool has no duplicate queries, so no query can land in two splits."""
    rng = random.Random(seed)
    by_bucket: dict[str, list[dict]] = defaultdict(list)
    for s in sorted(pool, key=lambda s: s["id"]):
        by_bucket[call_bucket(len(s["answers"]))].append(s)
    q = {k: quotas(sizes[k], shares) for k in SPLITS}
    out: dict[str, list[dict]] = {k: [] for k in SPLITS}
    for b in BUCKETS:  # fixed order -> same rng sequence every run
        items = by_bucket[b][:]
        need = sum(q[k][b] for k in SPLITS)
        if len(items) < need:
            raise ValueError(f"bucket {b}: need {need} samples, pool has {len(items)}")
        rng.shuffle(items)
        start = 0
        for k in SPLITS:
            out[k] += items[start:start + q[k][b]]
            start += q[k][b]
    return {k: sorted((annotate(s) for s in v), key=lambda s: s["id"]) for k, v in out.items()}


def load_split(name: str) -> list[dict]:
    return read_jsonl(SPLIT_DIR / f"{name}.jsonl")


# ---------------------------------------------------------------- few-shot demos
def _skips_optional(s: dict) -> bool:
    """Some call's tool has an optional param that the gold call leaves out."""
    return any(isinstance(v, dict) and is_optional(v) and p not in c["arguments"]
               for c in s["answers"] for p, v in tool_params(s["tools"], c["name"]).items())


DEMO_RULES = (
    # D1: one call, pick 1 tool out of 3+, one string arg          -> tool choice
    ("D1_select_among_many", lambda s: s["n_calls"] == 1 and s["n_tools"] >= 3 and s["n_args"] == 1
     and all(isinstance(v, str) for v in s["answers"][0]["arguments"].values())),
    # D2: same function twice with different args, a numeric arg    -> parallel calls; 5, not "5"
    ("D2_parallel_same_fn", lambda s: s["n_calls"] == 2 and s["n_distinct_fns"] == 1
     and any(_is_number(v) for c in s["answers"] for v in c["arguments"].values())),
    # D3: two different functions, each with 1+ args, 3+ tools, an optional param skipped
    #     -> several tools in one answer; don't add unasked defaults
    ("D3_multiple_fns_omit_optional", lambda s: s["n_calls"] == 2 and s["n_distinct_fns"] == 2
     and s["n_tools"] >= 3 and all(c["arguments"] for c in s["answers"]) and _skips_optional(s)),
)


def select_demos(train: list[dict], held_out: list[dict]) -> list[dict]:
    """Pick 3 demos from train by fixed rules (no model outputs involved).

    held_out = val + test. A demo may not use any function that appears in a held-out
    gold call, so held-out scores aren't inflated by copying a demo. The 3 demos use
    different functions. Ties -> shortest (tool JSON + query chars), then lowest id.
    """
    banned = {c["name"] for s in held_out for c in s["answers"]}

    def size(s):
        return len(json.dumps(s["tools"], ensure_ascii=False)) + len(s["query"])

    used_ids, used_fn, demos = set(), set(), []
    for tag, ok in DEMO_RULES:
        cands = [s for s in train
                 if s["id"] not in used_ids and not s["gt_missing_required"]
                 and not ({c["name"] for c in s["answers"]} & (banned | used_fn)) and ok(s)]
        if not cands:
            raise ValueError(f"no train sample satisfies demo rule {tag}")
        cands.sort(key=lambda s: (size(s), s["id"]))
        pick = dict(cands[0])
        pick["demo_role"] = tag
        demos.append(pick)
        used_ids.add(pick["id"])
        used_fn |= {c["name"] for c in pick["answers"]}
    return demos
