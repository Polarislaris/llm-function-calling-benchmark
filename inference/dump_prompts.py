"""Rebuild prompts.jsonl for an existing run and check each prompt's token count
matches the prompt_tokens recorded at generation time.

    python inference/dump_prompts.py outputs/runs/base_val_0shot outputs/runs/base_val_3shot
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer  # noqa: E402

from fc.data import load_split  # noqa: E402
from fc.io import read_jsonl, sha256_file  # noqa: E402
from fc.paths import MODEL, SPLIT_DIR  # noqa: E402
from fc.prompts import build_messages, render  # noqa: E402


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    for run_dir in map(Path, sys.argv[1:]):
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if cfg.get("split_sha256"):
            assert cfg["split_sha256"] == sha256_file(SPLIT_DIR / f"{cfg['split']}.jsonl"), \
                "split file changed since this run"
        demos = read_jsonl(SPLIT_DIR / "fewshot_demos.jsonl") if cfg["shots"] else None
        assert [d["id"] for d in demos or []] == cfg["demo_ids"], "demo file changed since this run"
        rows = {r["id"]: r for r in load_split(cfg["split"])}
        preds = read_jsonl(run_dir / "predictions.jsonl")
        bad = 0
        with open(run_dir / "prompts.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for p in sorted(preds, key=lambda p: p["id"]):
                text = render(tok, build_messages(rows[p["id"]], demos))
                bad += len(tok(text)["input_ids"]) != p["prompt_tokens"]
                f.write(json.dumps({"id": p["id"], "prompt": text}, ensure_ascii=False) + "\n")
        print(f"{run_dir.name}: {len(preds)} prompts written, token count mismatches: {bad}")


if __name__ == "__main__":
    main()
