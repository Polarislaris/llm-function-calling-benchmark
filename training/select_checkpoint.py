"""Pick the LoRA checkpoint from the val runs of config C (0-shot), by a rule fixed in advance:

  1. highest val full-call accuracy (full_correct)
  2. tie -> lower val loss
  3. tie -> earlier epoch
D uses the same checkpoint (no separate pick on 3-shot results).

Expects, for every epoch folder epK in the training run, a scored, complete val run
outputs/runs/lora_val_0shot_epK made from that exact adapter (checked by its hash).

    python training/select_checkpoint.py outputs/checkpoints/lora_r8
    python training/select_checkpoint.py outputs/checkpoints/lora_r8_n500 --prefix n500_   # val runs lora_val_0shot_n500_epK
Writes <train run>/selected.json  ({"path": ..., "checkpoint": ..., "candidates": [...]}).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.io import read_jsonl, sha256_file  # noqa: E402
from fc.paths import RUNS_DIR  # noqa: E402

RULE = "max val full_correct (0-shot); tie -> lower val loss; tie -> earlier epoch"


def choose(cands: list[dict]) -> dict:
    """cands: [{"epoch": int, "full_correct": float, "val_loss": float, ...}]"""
    return min(cands, key=lambda c: (-c["full_correct"], c["val_loss"], c["epoch"]))


def collect(train_dir: Path, runs_dir: Path = RUNS_DIR, prefix: str = "") -> list[dict]:
    """prefix: checkpoint-name prefix of the val runs, e.g. "n500_" -> lora_val_0shot_n500_ep1."""
    val_loss = {r["epoch"]: r["val_loss"] for r in read_jsonl(train_dir / "eval_log.jsonl")}
    cands = []
    for ep_dir in sorted(train_dir.glob("ep*"), key=lambda p: int(p.name[2:])):
        epoch = int(ep_dir.name[2:])
        run = runs_dir / f"lora_val_0shot_{prefix}{ep_dir.name}"
        if not (run / "summary.json").exists():
            raise SystemExit(f"missing {run}/summary.json: run inference/run_inference.py --split val "
                             f"--shots 0 --adapter {ep_dir} --checkpoint {prefix}{ep_dir.name}, then evaluation/score.py")
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        weights = sha256_file(ep_dir / "adapter_model.safetensors")
        if cfg.get("adapter_sha256") != weights:
            raise SystemExit(f"{run} was not made with the adapter in {ep_dir}")
        if not summary.get("complete") or cfg.get("shots") != 0 or cfg.get("split") != "val":
            raise SystemExit(f"{run} is not a complete 0-shot val run")
        cands.append({"epoch": epoch, "checkpoint": ep_dir.name, "path": str(ep_dir),
                      "run": run.name, "full_correct": summary["full_correct"],
                      "full_correct_ci": summary.get("full_correct_ci"),
                      "val_loss": val_loss[epoch], "adapter_sha256": weights})
    if not cands:
        raise SystemExit(f"no ep* checkpoints in {train_dir}")
    return cands


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("train_dir")
    ap.add_argument("--prefix", default="", help='val runs are lora_val_0shot_<prefix>epK, e.g. --prefix n500_')
    args = ap.parse_args()
    train_dir = Path(args.train_dir)
    cands = collect(train_dir, prefix=args.prefix)
    best = choose(cands)
    path = Path(best["path"])
    try:
        path = path.resolve().relative_to(ROOT)   # portable between machines
    except ValueError:
        pass
    out = {"path": str(path), "checkpoint": best["checkpoint"], "rule": RULE, "candidates": cands}
    (train_dir / "selected.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for c in cands:
        mark = "  <- selected" if c is best else ""
        print(f"  {c['checkpoint']}: val full_correct {c['full_correct']:.4f}, val loss {c['val_loss']:.4f}{mark}")
    print(f"selected {out['path']}")


if __name__ == "__main__":
    main()
