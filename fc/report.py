"""The four configurations and the planned comparisons, shared by compare_all.py and make_figures.py."""
from __future__ import annotations

import json
from pathlib import Path

from .data import load_split
from .io import read_jsonl
from .paths import CHECKPOINT_DIR, RUNS_DIR

CONFIGS = ("A", "B", "C", "D")
LABEL = {"A": "Base, 0-shot", "B": "Base, 3-shot", "C": "LoRA, 0-shot", "D": "LoRA, 3-shot"}
MODEL = {"A": "base", "B": "base", "C": "lora", "D": "lora"}
SHOTS = {"A": 0, "B": 3, "C": 0, "D": 3}

# (from, to, what the difference "to - from" measures). The first two are the proposal's primary
# comparisons; all four form the Holm family.
COMPARISONS = (
    ("A", "C", "LoRA effect, 0-shot"),
    ("B", "D", "LoRA effect, 3-shot"),
    ("A", "B", "3-demo effect, base model"),
    ("C", "D", "3-demo effect, LoRA model"),
)


def run_dirs(split: str = "test", runs_dir: Path = RUNS_DIR, ckpt_dir: Path = CHECKPOINT_DIR / "lora_r8") -> dict:
    """Config letter -> run folder. On val, C is the run of the selected checkpoint (selected.json)."""
    c = f"lora_{split}_0shot"
    if split == "val":
        sel = json.loads((ckpt_dir / "selected.json").read_text(encoding="utf-8"))
        c = f"lora_val_0shot_{sel['checkpoint']}"
    names = {"A": f"base_{split}_0shot", "B": f"base_{split}_3shot", "C": c, "D": f"lora_{split}_3shot"}
    return {k: Path(runs_dir) / v for k, v in names.items()}


def load_runs(split: str = "test", runs_dir: Path = RUNS_DIR) -> dict:
    """-> {"ids", "samples" (id -> annotated split row), "dirs", "scores" (cfg -> rows in id order),
    "summary", "errors" (cfg -> errors_summary.json)}. Fails loudly if the runs are not comparable."""
    dirs = run_dirs(split, runs_dir)
    samples = {r["id"]: r for r in load_split(split)}
    ids = list(samples)
    out = {"split": split, "ids": ids, "samples": samples, "dirs": dirs, "scores": {}, "summary": {},
           "errors": {}, "config": {}}
    hashes = set()
    for k, d in dirs.items():
        by_id = {s["id"]: s for s in read_jsonl(d / "scores.jsonl")}
        assert set(by_id) == set(ids), f"{d.name}: scores.jsonl does not cover exactly the {split} split"
        out["scores"][k] = [by_id[i] for i in ids]
        out["summary"][k] = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        out["errors"][k] = json.loads((d / "errors_summary.json").read_text(encoding="utf-8"))
        cfg = out["config"][k] = json.loads((d / "config.json").read_text(encoding="utf-8"))
        hashes.add(cfg["split_sha256"])
        assert cfg["shots"] == SHOTS[k] and (cfg["adapter"] is not None) == (MODEL[k] == "lora"), d.name
        n_ok = sum(s["full_correct"] for s in out["scores"][k])
        assert abs(n_ok / len(ids) - out["summary"][k]["full_correct"]) < 1e-9, f"{d.name}: scores != summary"
        assert len(ids) - n_ok == out["errors"][k]["n_errors"], f"{d.name}: errors_summary is stale"
    assert len(hashes) == 1, "the four runs used different split files"
    return out


def vec(runs: dict, cfg: str, metric: str = "full_correct", ids=None) -> list:
    """Per-sample values of one metric, in split order (None kept, e.g. arg_f1 when the tools are wrong)."""
    keep = None if ids is None else set(ids)
    return [s[metric] for s in runs["scores"][cfg] if keep is None or s["id"] in keep]
