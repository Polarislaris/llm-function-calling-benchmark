"""Training data encoding, batching, schedule and checkpoint choice. No model needed
(collate is skipped when torch isn't installed).

    python tests/test_training.py      (or: python -m pytest tests -q)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fc.prompts import target_text  # noqa: E402
from training.select_checkpoint import choose  # noqa: E402
from training.sft_data import (END, IGNORE, encode, encode_split, length_grouped_batches,  # noqa: E402
                               n_target_tokens)
from training.train_lora import parse_args, schedule_steps  # noqa: E402

END_ID = 1_000_000


class FakeTok:
    """Character-level tokenizer with one special token, enough to test the masking logic."""
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        text = "".join(f"<{m['role']}>{m['content']}{END}" for m in messages)
        return text + "<assistant><think></think>" if add_generation_prompt else text

    def __call__(self, text, add_special_tokens=True):
        ids = []
        for k, part in enumerate(text.split(END)):
            if k:
                ids.append(END_ID)
            ids += [ord(c) for c in part]
        return {"input_ids": ids}

    def convert_tokens_to_ids(self, token):
        return END_ID if token == END else None


SAMPLE = {"id": 7, "query": "q", "tools": [{"name": "f"}],
          "answers": [{"name": "f", "arguments": {"a": 1}}, {"name": "f", "arguments": {"a": 2}}]}


def test_encode_masks_prompt_and_ends_with_im_end():
    tok = FakeTok()
    e = encode(SAMPLE, tok, max_len=10_000)
    target = tok(target_text(SAMPLE) + END)["input_ids"]
    n_prompt = len(e["input_ids"]) - len(target)
    assert e["input_ids"][n_prompt:] == target and e["input_ids"][-1] == END_ID
    assert e["labels"][:n_prompt] == [IGNORE] * n_prompt and e["labels"][n_prompt:] == target
    assert n_target_tokens([e]) == len(target)


def test_too_long_raises_or_is_dropped():
    tok = FakeTok()
    try:
        encode(SAMPLE, tok, max_len=10)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    kept, dropped = encode_split([SAMPLE], tok, max_len=10, drop_long=True)
    assert kept == [] and dropped == [7]


def test_length_grouped_batches():
    lengths = [((i * 37) % 101) + 1 for i in range(103)]
    b1 = length_grouped_batches(lengths, 4, seed=1, mega=5)
    assert sorted(i for b in b1 for i in b) == list(range(103))
    assert all(len(b) <= 4 for b in b1) and sum(len(b) < 4 for b in b1) <= 6   # one short batch per chunk at most
    assert b1 == length_grouped_batches(lengths, 4, seed=1, mega=5)
    assert b1 != length_grouped_batches(lengths, 4, seed=2, mega=5)
    for b in b1:   # inside a batch, lengths are sorted (from the chunk sort)
        assert [lengths[i] for i in b] == sorted((lengths[i] for i in b), reverse=True)


def test_collate():
    try:
        import torch  # noqa: F401
    except ImportError:
        print("  (skipped: no torch)")
        return
    from training.sft_data import collate
    b = collate([{"input_ids": [5, 6, 7], "labels": [IGNORE, 6, 7]}, {"input_ids": [8], "labels": [8]}], pad_id=0)
    assert b["input_ids"].tolist() == [[5, 6, 7], [8, 0, 0]]
    assert b["labels"].tolist() == [[IGNORE, 6, 7], [8, IGNORE, IGNORE]]
    assert b["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]


def test_schedule_and_args():
    assert schedule_steps(3000, 4, 4, 2, 0.03) == (188, 376, 11)
    assert schedule_steps(3000, 16, 1, 2, 0.03) == (188, 376, 11)     # same schedule on A100 settings
    a = parse_args([])
    assert (a.rank, a.alpha, a.lr, a.epochs, a.eff_batch) == (8, 16, 2e-4, 2, 16)
    try:
        parse_args(["--eff-batch", "16", "--micro-batch", "3"])
        raise AssertionError("expected an error")
    except SystemExit:
        pass


def test_choose_checkpoint_rule():
    c = [{"epoch": 1, "full_correct": 0.80, "val_loss": 0.30},
         {"epoch": 2, "full_correct": 0.82, "val_loss": 0.35}]
    assert choose(c)["epoch"] == 2                                   # higher accuracy wins
    c[1]["full_correct"] = 0.80
    assert choose(c)["epoch"] == 1                                   # tie -> lower val loss
    c[1]["val_loss"] = 0.30
    assert choose(c)["epoch"] == 1                                   # tie -> earlier epoch


def test_select_checkpoint_end_to_end():
    import json
    import tempfile
    from fc.io import sha256_file
    from training.select_checkpoint import collect
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        train_dir, runs = d / "lora_r8", d / "runs"
        logs = []
        for ep, acc, vl in ((1, 0.70, 0.30), (2, 0.74, 0.32)):
            (train_dir / f"ep{ep}").mkdir(parents=True)
            (train_dir / f"ep{ep}" / "adapter_model.safetensors").write_bytes(bytes([ep]) * 10)
            logs.append(json.dumps({"epoch": ep, "val_loss": vl}))
            run = runs / f"lora_val_0shot_ep{ep}"
            run.mkdir(parents=True)
            sha = sha256_file(train_dir / f"ep{ep}" / "adapter_model.safetensors")
            (run / "config.json").write_text(json.dumps({"adapter_sha256": sha, "shots": 0, "split": "val"}))
            (run / "summary.json").write_text(json.dumps({"full_correct": acc, "complete": True}))
        (train_dir / "eval_log.jsonl").write_text("\n".join(logs) + "\n")
        cands = collect(train_dir, runs)
        assert [c["epoch"] for c in cands] == [1, 2] and choose(cands)["checkpoint"] == "ep2"
        # a val run made with another adapter is refused
        (runs / "lora_val_0shot_ep2" / "config.json").write_text(
            json.dumps({"adapter_sha256": "other", "shots": 0, "split": "val"}))
        try:
            collect(train_dir, runs)
            raise AssertionError("expected a refusal")
        except SystemExit as e:
            assert "not made with the adapter" in str(e)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
