"""Raw xLAM-60k -> clean single-call pool -> fixed train/val/test splits + few-shot demos."""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "xlam_function_calling_60k.json"
SPLIT_DIR = ROOT / "data" / "splits"
# sha256 of the official xLAM file; checked on every run so everyone has the same data
OFFICIAL_SHA256 = "4ef5c6f0dc552f2231f93f5853a9ef431e9e806d7aa514d0f6b615606ce576c6"

SEED = 42
SIZES = {"train": 3000, "val": 300, "test": 400}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_query(q: str) -> str:
    """Lowercase + squash spaces. Two queries with the same key count as duplicates."""
    return re.sub(r"\s+", " ", q.strip().lower())


def is_optional(spec: dict) -> bool:
    """xLAM has no 'required' field. We call a param optional if its type
    says 'optional' or it has a default."""
    return "optional" in str(spec.get("type", "")).lower() or "default" in spec


def clean(raw: list[dict]) -> tuple[list[dict], Counter]:
    """Filter in a fixed order, then dedup by query. Returns (pool, drop counts)."""
    stats: Counter = Counter(raw=len(raw))
    kept = []
    for r in raw:
        try:
            answers = json.loads(r["answers"])
            tools = json.loads(r["tools"])
        except (json.JSONDecodeError, TypeError):
            stats["drop_unparseable"] += 1
            continue
        if not isinstance(answers, list) or len(answers) != 1:
            stats["drop_not_single_call"] += 1
            continue
        ans = answers[0]
        names = [t.get("name") for t in tools]
        if len(names) != len(set(names)):
            # two tools share a name: the answer is ambiguous
            stats["drop_duplicate_tool_name"] += 1
            continue
        if ans.get("name") not in names:
            stats["drop_gt_not_in_tools"] += 1
            continue
        args = ans.get("arguments")
        params = next(t for t in tools if t["name"] == ans["name"]).get("parameters") or {}
        if not isinstance(args, dict) or not isinstance(params, dict):
            stats["drop_bad_arguments"] += 1
            continue
        if set(args) - set(params):
            # answer uses a param the tool doesn't have
            stats["drop_arg_not_in_schema"] += 1
            continue
        kept.append({
            "id": r["id"],
            "query": r["query"],
            "tools": tools,
            "answer": {"name": ans["name"], "arguments": args},
        })
    stats["after_validity_filters"] = len(kept)

    # Dedup by normalized query. Copies with different answers: drop the whole group
    # (can't tell which label is right). Otherwise keep the lowest id.
    groups: dict[str, list[dict]] = defaultdict(list)
    for s in kept:
        groups[norm_query(s["query"])].append(s)
    deduped = []
    for key, items in groups.items():
        answers = {json.dumps(s["answer"], sort_keys=True) for s in items}
        if len(answers) > 1:
            stats["drop_conflicting_duplicate_query"] += len(items)
            continue
        items.sort(key=lambda s: s["id"])
        deduped.append(items[0])
        stats["drop_duplicate_query"] += len(items) - 1
    deduped.sort(key=lambda s: s["id"])
    stats["clean_pool"] = len(deduped)
    return deduped, stats


def annotate(s: dict) -> dict:
    """Add counts used for the analysis breakdowns (n_tools, n_args, ...)."""
    tool = next(t for t in s["tools"] if t["name"] == s["answer"]["name"])
    params = tool.get("parameters") or {}
    s = dict(s)
    s["n_tools"] = len(s["tools"])
    s["n_args"] = len(s["answer"]["arguments"])
    s["n_required"] = sum(not is_optional(v) for v in params.values() if isinstance(v, dict))
    # gold answer skips a required param (data noise; never used as a demo)
    s["gt_missing_required"] = any(
        isinstance(v, dict) and not is_optional(v) and p not in s["answer"]["arguments"]
        for p, v in params.items()
    )
    return s


def split(pool: list[dict], seed: int = SEED, sizes: dict = SIZES) -> dict[str, list[dict]]:
    """Shuffle once (seed 42) and cut. The pool has no duplicate queries,
    so no query can land in two splits."""
    rng = random.Random(seed)
    idx = list(range(len(pool)))
    rng.shuffle(idx)
    out, start = {}, 0
    for name in ("train", "val", "test"):
        n = sizes[name]
        out[name] = sorted((annotate(pool[i]) for i in idx[start:start + n]), key=lambda s: s["id"])
        start += n
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_split(name: str) -> list[dict]:
    return read_jsonl(SPLIT_DIR / f"{name}.jsonl")


# ---------------------------------------------------------------- few-shot demos
def select_demos(train: list[dict], dev: list[dict]) -> list[dict]:
    """Pick 3 demos from train by fixed rules (no model outputs involved):

      D1  1 tool out of 3+, one string arg            -> tool choice
      D2  2+ args, one is a number                    -> 5, not "5"
      D3  tool has an optional param the answer skips -> don't add defaults

    A demo's function must not be the answer of any val sample (dev), so val scores
    aren't inflated by copying. Ties -> shortest (fewest tokens), then lowest id.
    """
    banned = {s["answer"]["name"] for s in dev}

    def tool_of(s):
        return next(t for t in s["tools"] if t["name"] == s["answer"]["name"])

    def size(s):
        return len(json.dumps(s["tools"], ensure_ascii=False)) + len(s["query"])

    rules = [
        ("D1_select_among_many", lambda s: s["n_tools"] >= 3 and s["n_args"] == 1
         and all(isinstance(v, str) for v in s["answer"]["arguments"].values())),
        ("D2_multi_arg_numeric", lambda s: s["n_tools"] >= 2 and s["n_args"] >= 2
         and any(isinstance(v, (int, float)) and not isinstance(v, bool)
                 for v in s["answer"]["arguments"].values())),
        ("D3_omit_optional", lambda s: s["n_tools"] >= 2 and s["n_args"] >= 1
         and any(is_optional(v) and p not in s["answer"]["arguments"]
                 for p, v in (tool_of(s).get("parameters") or {}).items())),
    ]
    used_ids, used_fn, demos = set(), set(), []
    for tag, ok in rules:
        cands = [s for s in train
                 if s["id"] not in used_ids and s["answer"]["name"] not in banned | used_fn
                 and not s["gt_missing_required"] and ok(s)]
        cands.sort(key=lambda s: (size(s), s["id"]))
        pick = dict(cands[0])
        pick["demo_role"] = tag
        demos.append(pick)
        used_ids.add(pick["id"])
        used_fn.add(pick["answer"]["name"])
    return demos
